"""Local, opt-in benchmark. Run from a checkout with python -m benchmarks.multilingual."""
import argparse
import gc
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections import Counter
from pathlib import Path

from skill_router import SkillIndex, __version__
from skill_router.cache import CachedEmbedder
from skill_router.ollama import EmbeddingGemma

DATA = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
CATALOG = [dict(id=i, name=n, description=d) for i, n, d in DATA["catalog"]]
CASES = [(lang, row[1 + i], set(row[0])) for row in DATA["queries"]
         for i, lang in enumerate(DATA["languages"])]
MODES = ("bm25", "fallback", "adaptive", "semantic", "hybrid")
OPTIONS = dict(budget=512, limit=3)


class Meter(EmbeddingGemma):
    docs = queries = 0

    def embed_documents(self, documents):
        self.docs += len(documents)
        return super().embed_documents(documents)

    def embed_query(self, query):
        self.queries += 1
        return super().embed_query(query)


def lookup(index, query, mode):
    return index.search(query=query, ranking=mode, **OPTIONS)


def reload_probe(path, model):
    provider = Meter()
    started = time.perf_counter()
    index = SkillIndex(CATALOG, embedder=CachedEmbedder(provider, path, scope="benchmark", model=model))
    result = lookup(index, CASES[0][1], "semantic")
    return dict(ms=round((time.perf_counter() - started) * 1000, 3), docs=provider.docs,
                queries=provider.queries, ids=[s["id"] for s in result["skills"]])


def cache_test(model, repeats):
    # New interpreter per measurement. Exclude process launch and model startup.
    with tempfile.TemporaryDirectory() as folder:
        times = {"empty": [], "populated": []}
        for run in range(repeats):
            path = Path(folder) / f"cache{run}.sqlite"
            for state in times:
                raw = subprocess.check_output([sys.executable, "-m", "benchmarks.multilingual",
                                               "--probe", str(path), "--model", model])
                probe = json.loads(raw)
                assert probe["docs"] == (len(CATALOG) if state == "empty" else 0)
                assert probe["queries"] == 1
                if state == "empty":
                    before = probe["ids"]
                else:
                    assert before == probe["ids"]
                times[state].append(probe["ms"])
        return dict(samples_ms=times, file_bytes=path.stat().st_size)


def memory(mode):
    gc.collect()
    tracemalloc.start()
    try:
        index = SkillIndex(CATALOG, embedder=Meter())
        for _, query, _ in CASES:
            lookup(index, query, mode)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def metrics(rows):
    single = [r for r in rows if r["targets"] == 1]
    multi = [r for r in rows if r["targets"] > 1]
    negative = [r for r in rows if not r["targets"]]
    return dict(top1=sum(r["first"] for r in single), single=len(single),
                all_top3=sum(r["complete"] for r in single + multi), positive=len(single + multi),
                multi_top3=sum(r["complete"] for r in multi), multi=len(multi),
                false_positives=sum(bool(r["ids"]) for r in negative), negative=len(negative),
                embedded=sum(r["embedded"] for r in rows))


def run(model, repeats):
    provider = Meter()
    index = SkillIndex(CATALOG, embedder=provider)
    lookup(index, CASES[0][1], "semantic")  # warm the model and document vectors
    summary = dict(version=__version__, python=platform.python_version(), os=platform.system(),
                   arch=platform.machine(), model=model, repeats=repeats, catalog=len(CATALOG),
                   options=OPTIONS, min_similarity=0.35, min_coverage=0.5)
    summary["cache"] = cache_test(model, repeats)
    rows = {mode: {} for mode in MODES}
    times = {mode: [] for mode in MODES}
    tasks = [(mode, i) for mode in MODES for i in range(len(CASES))]
    rng = random.Random(399)
    for _ in range(repeats):
        rng.shuffle(tasks)
        for mode, i in tasks:
            lang, query, gold = CASES[i]
            before = provider.queries
            start = time.perf_counter_ns()
            result = lookup(index, query, mode)
            times[mode].append((time.perf_counter_ns() - start) / 1e6)
            ids = [s["id"] for s in result["skills"]]
            assert len(ids) <= OPTIONS["limit"] and result["used"] <= OPTIONS["budget"]
            record = dict(case=i, language=lang, targets=len(gold), ids=ids,
                          first=bool(ids and ids[0] in gold), complete=bool(gold and gold <= set(ids)),
                          embedded=provider.queries - before, mode=result["mode"])
            if rows[mode].setdefault(i, record) != record:
                raise ValueError(f"Inconsistent ranks for {mode}, case {i}")
    summary["modes"] = {}
    for mode in MODES:
        ordered = [rows[mode][i] for i in range(len(CASES))]
        latency = sorted(times[mode])
        summary["modes"][mode] = dict(
            **metrics(ordered), p50_ms=round(statistics.median(latency), 4),
            p95_ms=round(latency[math.ceil(0.95 * len(latency)) - 1], 4),
            python_peak_bytes=memory(mode),
            languages={lang: metrics([r for r in ordered if r["language"] == lang])
                       for lang in DATA["languages"]})
    for base in ("bm25", "fallback"):
        pairs = [(rows[base][i], rows["adaptive"][i]) for i in range(len(CASES))]
        summary["adaptive_vs_" + base] = dict(
            gains=[a["case"] for b, a in pairs if a["complete"] and not b["complete"]],
            losses=[b["case"] for b, a in pairs if b["complete"] and not a["complete"]])
    summary["cases"] = {mode: [rows[mode][i] for i in range(len(CASES))] for mode in MODES}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Record the local embeddinggemma revision")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.probe:
        print(json.dumps(reload_probe(args.probe, args.model)))
    else:
        report = run(args.model, args.repeats)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
