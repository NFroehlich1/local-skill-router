import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

from skill_router import RouterError, SkillIndex, read_catalog
from skill_router.core import parse_json

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "examples" / "catalog.jsonl"


def ids(response):
    return [item["id"] for item in response["skills"]]


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(read_catalog(CATALOG))
        self.index = SkillIndex(self.rows)

    def test_preserve_catalog_and_order(self):
        r = self.index.select(query="unrelated", budget=2000)
        self.assertEqual(r["mode"], "catalog")
        self.assertEqual(r["skills"], self.rows)
        self.assertFalse(r["truncated"])

    def test_dynamic(self):
        r = self.index.select(query="Rechnungen aus PDF in Excel übertragen", budget=300)
        self.assertEqual(r["mode"], "bm25")
        self.assertEqual(set(ids(r)), {"files:pdf", "files:sheet"})

    def test_followup(self):
        r = self.index.search(query="Excel PDF", budget=500, exclude_ids=["files:pdf"])
        self.assertEqual(ids(r), ["files:sheet"])

    def test_absence(self):
        r = self.index.search(query="Zebras", budget=10000)
        self.assertEqual((r["context"], r["mode"], r["used"]), ("", "no_match", 0))
        self.assertEqual(SkillIndex([]).select(query="x", budget=1)["mode"], "empty")

    def test_no_silent_required_drop(self):
        with self.assertRaises(RouterError) as error:
            self.index.select(query="pdf", budget=5, required_ids=["files:sheet"])
        self.assertEqual(error.exception.code, "required_overflow")
        self.assertEqual(error.exception.status, 422)

    def test_required_pin_and_dedup(self):
        r = self.index.select(query="PDF", required_ids=["files:sheet"] * 2, budget=200, limit=1)
        self.assertEqual(ids(r), ["files:sheet"])
        self.assertTrue(r["truncated"])

    def test_unavailable(self):
        with self.assertRaises(RouterError) as exc:
            self.index.search(query="PDF", budget=5000, required_ids=["private"])
        self.assertEqual(exc.exception.code, "skill_unavailable")

    def test_mutation_isolation(self):
        self.rows[0]["name"] = "changed"
        self.index.search(query="PDF", budget=500)["skills"][0]["id"] = "oops"
        self.assertEqual(self.index.search(query="PDF", budget=500)["skills"][0]["name"], "PDF lesen")
        self.assertEqual(ids(self.index.search(query="PDF", budget=500)), ["files:pdf"])

    def test_budget_exact_unicode(self):
        n = self.index.search(query="PDF", budget=500)["used"]
        self.assertEqual(len(ids(self.index.search(query="PDF", budget=n))), 1)
        self.assertEqual(self.index.search(query="PDF", budget=n-1)["mode"], "budget_too_small")

    def test_skip_huge(self):
        rows = [dict(self.rows[0], description="PDF " * 300), dict(self.rows[1], description="PDF")]
        self.assertEqual(ids(SkillIndex(rows).search(query="PDF", budget=110)), ["files:sheet"])

    def test_same_name_distinct_ids(self):
        row = self.rows[0]
        idx = SkillIndex([row, dict(row, id="another")])
        self.assertEqual(ids(idx.search(query="PDF", budget=500)), ["another", "files:pdf"])
        with self.assertRaises(RouterError):
            SkillIndex([row, row])

    def test_counter_nonadditive(self):
        def count(s):
            return (len(s.encode()) + 2) // 3 + 7
        idx = SkillIndex(self.rows, count_tokens=count)
        for budget in range(1, 300):
            r = idx.search(query="PDF Excel Folien", budget=budget)
            self.assertEqual(r["unit"], "tokens")
            self.assertEqual(r["used"], count(r["context"]) if r["context"] else 0)
            self.assertLessEqual(r["used"], budget)

    def test_invariants(self):
        rand = random.Random(7)
        for _ in range(350):
            budget = rand.randrange(1, 850)
            limit = rand.randrange(1, 7)
            r = rand.choice([self.index.search, self.index.select])(
                query="Zeiten Termine Dokument Excel PDF Folien", budget=budget, limit=limit,
                exclude_ids=["calendar:find"])
            self.assertNotIn("calendar:find", ids(r))
            self.assertEqual(len(set(ids(r))), len(ids(r)))
            self.assertLessEqual(len(ids(r)), limit)
            self.assertLessEqual(r["used"], budget)
            self.assertEqual(r["used"], len(r["context"].encode()))
            self.assertEqual([json.loads(x) for x in r["context"].splitlines()], r["skills"])

    def test_query_vector(self):
        idx = SkillIndex([dict(self.rows[0], vector=[1, 0]), dict(self.rows[1], vector=[0, 1])])
        r = idx.search(query="unrelated", budget=500, query_vector=[0, 7])
        self.assertEqual((r["mode"], ids(r)), ("hybrid", ["files:sheet"]))
        self.assertNotIn("vector", r["context"])
        self.assertEqual(ids(idx.search(query="PDF", budget=500, query_vector=[1, 0])), ["files:pdf"])
        self.assertEqual(ids(idx.search(query="PDF", budget=500, query_vector=[0, 1])),
                         ["files:pdf", "files:sheet"])
        self.assertEqual(ids(idx.search(query="PDF", budget=500, query_vector=[1, 0],
                                        exclude_ids=["files:pdf"])), [])

    def test_bad_vector(self):
        for bad in [[], [0, 0], [1, False], [float("nan")], [1], [10 ** 999]]:
            with self.assertRaises(RouterError):
                self.index.select(query="pdf", budget=5000, query_vector=bad)
        with self.assertRaises(RouterError):
            SkillIndex([dict(self.rows[0], vector=[1]), self.rows[1]])

    def test_input_rejection(self):
        for req in [{"budget": 0}, {"budget": True}, {"query": " "}, {"query": "\ud800"},
                    {"limit": 2.5}, {"required_ids": "a"}, {"unknown": True},
                    {"required_ids": ["x"], "exclude_ids": ["x"]}]:
            with self.assertRaises(RouterError):
                self.index.route("select", dict({"query": "pdf", "budget": 1000}, **req))
        for raw in ['{"key":true,"key":false}', "NaN", "{"]:
            with self.assertRaises(RouterError):
                parse_json(raw)
        with self.assertRaises(RouterError):
            SkillIndex([dict(self.rows[0], instructions="hidden")])

    def test_cli(self):
        for body, code in [('{"query":"PDF","budget":150}', 0), ('{}', 2)]:
            proc = subprocess.run([sys.executable, "-m", "skill_router", "search", str(CATALOG)],
                                  input=body, text=True, cwd=ROOT, capture_output=True)
            self.assertEqual(proc.returncode, code)
            self.assertIn("error" if code else "context", json.loads(proc.stderr or proc.stdout))
