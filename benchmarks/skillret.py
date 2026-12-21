"""Run the real API against the pinned SkillRet test data. No network."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from skill_router import SkillIndex, read_catalog

SHA = {"qrels": "edbfae0b8109de460d54e27e6235b1b47316f34956744db0571ad1b4ddb860af",
       "queries": "4d07a35f40e597f8468c6dab480c95a1f9b40ecbde80274081ba2e7c643d0f6d",
       "skills": "1960453e422e4ba01977197580934ca3c02b2ac302dfa9c0d074707d961b7c81"}


def run(folder, check_fallback=False):
    def rows(name):
        path = folder / (name + ".jsonl")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                digest.update(chunk)
        if digest.hexdigest() != SHA[name]:
            raise ValueError("Unexpected dataset revision: " + name)
        return read_catalog(path)

    catalog = [{k: s[k] for k in ("id", "name", "description")} for s in rows("skills")]
    index = SkillIndex(catalog)
    if check_fallback:
        from unittest.mock import Mock
        provider = Mock()
        fallback = SkillIndex(catalog, embedder=provider)
    gold = defaultdict(set)
    for r in rows("qrels"):
        if r["relevance"] > 0:
            gold[r["query_id"]].add(r["skill_id"])
    runs = {"top10": {"budget": 16777216, "limit": 10}, "4KiB": {"budget": 4096}}
    summary = {}
    full = index.select(query="full catalog", budget=16777216)
    assert full["mode"] == "catalog"
    complete_ids = {}
    for name, options in runs.items():
        complete_ids[name] = set()
        over = 0
        total = any_hit = complete = multi = multi_complete = size = selected = 0
        for q in rows("queries"):
            result = index.select(query=q["query"], **options)
            if check_fallback and name == "4KiB":
                assert fallback.select(query=q["query"], **options) == result
                assert not provider.mock_calls
            found = {s["id"] for s in result["skills"]}
            expected = gold[q["id"]]
            assert result["used"] == len(result["context"].encode()) <= options["budget"]
            assert len(found) == len(result["skills"]) <= options.get("limit", len(catalog))
            assert [json.loads(line) for line in result["context"].split("\n") if line] == result["skills"]
            assert result["mode"] in ("bm25", "no_match", "budget_too_small")
            total += 1
            over += result["used"] > 4096
            if expected <= found:
                complete_ids[name].add(q["id"])
            size += result["used"]
            selected += len(found)
            any_hit += bool(found & expected)
            complete += expected <= found
            if len(expected) > 1:
                multi += 1
                multi_complete += expected <= found
        summary[name] = dict(queries=total, skills=len(catalog), any_hit=any_hit, over_4096=over,
                             all_hits=complete, multi_queries=multi, multi_all_hits=multi_complete,
                             mean_bytes=round(size / total, 2), mean_selected=round(selected / total, 2))
        print(name, summary[name], flush=True)
    fixed, capped = complete_ids["top10"], complete_ids["4KiB"]
    summary["comparison"] = {
        "catalog_bytes": full["used"],
        "complete_only_top10": len(fixed - capped),
        "complete_only_4KiB": len(capped - fixed),
        "complete_both": len(fixed & capped),
        "complete_neither": total - len(fixed | capped),
    }
    print("comparison", summary["comparison"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-fallback", action="store_true",
                        help="Assert that all 4 KiB requests keep lexical results without inference")
    args = parser.parse_args()
    data = run(args.folder, args.check_fallback)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
