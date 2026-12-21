"""Measure client costs with larger, unlabeled catalogs from the pinned SkillRet data."""
import argparse
import gc
import hashlib
import json
import math
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

from benchmarks.multilingual import CASES, Meter, lookup
from benchmarks.skillret import SHA
from skill_router import SkillIndex, read_catalog
from skill_router.cache import CachedEmbedder


def sample(folder):
    path = folder / "skills.jsonl"
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(65536), b""):
            digest.update(block)
    if digest.hexdigest() != SHA["skills"]:
        raise ValueError("Unexpected SkillRet revision")
    catalog = []
    for row in read_catalog(path):
        if len(row["description"]) <= 1024:
            catalog.append({k: row[k] for k in ("id", "name", "description")})
            if len(catalog) == 1000:
                return catalog
    raise ValueError("Insufficient records")


def measure(rows, model, path):
    backend = Meter()
    cache = CachedEmbedder(backend, path, scope="scale", model=model)
    start = time.perf_counter()
    index = SkillIndex(rows, embedder=cache)
    lookup(index, CASES[0][1], "semantic")
    cold = (time.perf_counter() - start) * 1000
    result = dict(size=len(rows), embedded_docs=backend.docs, first_ms=round(cold, 2),
                  file_bytes=path.stat().st_size)
    for mode in ("bm25", "adaptive", "hybrid"):
        elapsed = []
        before = backend.queries
        for _, query, _ in CASES:
            start = time.perf_counter_ns()
            lookup(index, query, mode)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        result[mode] = dict(p50_ms=round(statistics.median(elapsed), 3),
                            p95_ms=round(sorted(elapsed)[math.ceil(0.95 * len(elapsed)) - 1], 3),
                            embedded=backend.queries - before)
    del index
    for mode in ("bm25", "semantic"):
        gc.collect()
        tracemalloc.start()
        try:
            index = SkillIndex(rows, embedder=cache)
            lookup(index, CASES[0][1], mode)
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        result[mode + "_memory"] = dict(retained_bytes=current, peak_bytes=peak)
        del index
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    rows = sample(args.folder)
    Meter().embed_query("warm up")
    with tempfile.TemporaryDirectory() as folder:
        measurements = [measure(rows[:n], args.model, Path(folder) / str(n)) for n in (100, 1000)]
    print(json.dumps(dict(model=args.model, measurements=measurements), indent=2))
