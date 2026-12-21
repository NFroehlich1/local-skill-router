# SPDX-License-Identifier: MIT
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from skill_router import RouterError, SkillIndex
from skill_router.ollama import EmbeddingGemma

ROWS = [{"id": "a", "name": "Calendar", "description": "Schedule meetings"},
        {"id": "b", "name": "Invoice", "description": "Read bills"}]


def ids(result):
    return [s["id"] for s in result["skills"]]


class FakeEmbedder:
    def __init__(self):
        self.batches = []
        self.queries = []
        self.docs = [[1, 0], [0, 1]]
        self.vector = [0, 3]

    def embed_documents(self, documents):
        self.batches.append(documents)
        return iter(self.docs)

    def embed_query(self, query):
        self.queries.append(query)
        return self.vector


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.provider = FakeEmbedder()
        self.index = SkillIndex(ROWS, embedder=self.provider)

    def test_lazy_fallback(self):
        self.assertEqual(self.index.select(query="Rechnung", budget=500)["mode"], "catalog")
        self.assertEqual(self.index.select(query="calendar", budget=100)["mode"], "bm25")
        self.assertEqual(self.index.search(query="invoice", budget=1)["mode"], "budget_too_small")
        self.assertEqual(self.index.search(query="Rechnung", budget=500, ranking="bm25")["mode"], "no_match")
        self.assertEqual(self.index.search(query="Rechnung", budget=500, exclude_ids=["a", "b"])["mode"], "no_match")
        pinned = self.index.search(query="Rechnung", budget=500, limit=1, required_ids=["a"])
        self.assertEqual(ids(pinned), ["a"])
        self.assertFalse(self.provider.batches or self.provider.queries)
        r = self.index.select(query="Rechnung", budget=100)
        self.assertEqual((r["mode"], ids(r)), ("semantic", ["b"]))
        self.assertEqual(self.provider.batches, [[("Calendar", "Schedule meetings"), ("Invoice", "Read bills")]])
        self.assertEqual(self.provider.queries, ["Rechnung"])
        self.assertEqual(json.loads(r["context"]), ROWS[1])
        self.assertEqual(r["used"], len(r["context"].encode()))

    def test_modes_and_exclusions(self):
        for ranking, expected in [("fallback", ["a"]), ("semantic", ["b"]), ("hybrid", ["a", "b"])]:
            r = self.index.search(query="Calendar", budget=500, ranking=ranking)
            self.assertEqual(ids(r), expected)
        self.assertEqual(ids(self.index.search(query="Calendar", budget=500, exclude_ids=["a"])), ["b"])
        self.assertEqual(ids(self.index.search(query="Rechnung", budget=500, exclude_ids=["b"])), [])
        r = self.index.search(query="Rechnung", budget=500, required_ids=["a"])
        self.assertEqual(ids(r), ["a", "b"])
        self.assertEqual(len(self.provider.batches), 1)
        self.assertEqual(len(self.provider.queries), 5)

    def test_isolation_and_concurrency(self):
        def run(_):
            return ids(self.index.search(query="Rechnung", budget=100))
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.assertEqual(list(pool.map(run, range(15))), [["b"]] * 15)
        self.assertEqual(len(self.provider.batches), 1)
        other = SkillIndex(ROWS, embedder=self.provider)
        other.search(query="Rechnung", budget=500)
        self.assertEqual(len(self.provider.batches), 2)

    def test_precomputed(self):
        idx = SkillIndex([dict(row, vector=v) for row, v in zip(ROWS, self.provider.docs)])
        for strategy, expected in [("fallback", ["a"]), ("semantic", ["b"]), ("hybrid", ["a", "b"])]:
            r = idx.search(query="Calendar", budget=500, query_vector=[0, 1], ranking=strategy)
            self.assertEqual(ids(r), expected)

    def test_invalid_requests_before_inference(self):
        with self.assertRaises(RouterError):
            SkillIndex([dict(ROWS[0], vector=[1])], embedder=self.provider)
        for options in (dict(query_vector=[0, 1]), dict(ranking="auto"), dict(ranking=[]),
                        dict(required_ids=["hidden"]), dict(required_ids=["a", "b"], limit=1)):
            with self.assertRaises(RouterError):
                self.index.search(query="Rechnung", budget=500, **options)
        self.assertFalse(self.provider.batches or self.provider.queries)
        with self.assertRaises(RouterError) as ctx:
            SkillIndex(ROWS).search(query="x", budget=20, ranking="semantic")
        self.assertEqual(ctx.exception.code, "vector_mismatch")

    def test_malformed_batches_are_never_cached(self):
        for bad in ([], [[1]], [[1],[1],None], [[1],[1,0]], [[0],[1]], [[1],[float("nan")]]):
            self.provider.docs = bad
            with self.assertRaises(RouterError) as ctx:
                self.index.search(query="Rechnung", budget=200)
            self.assertEqual((ctx.exception.code, ctx.exception.status), ("embedding_error", 503))
        self.assertFalse(self.provider.queries)
        self.provider.docs = [[1, 0], [0, 1]]
        self.assertEqual(ids(self.index.search(query="Rechnung", budget=200)), ["b"])

    def test_bad_query_and_retry(self):
        for vector in ([0,0], [1], [True,0], [float("inf"),0]):
            self.provider.vector = vector
            with self.assertRaises(RouterError) as ctx:
                self.index.search(query="Rechnung", budget=200)
            self.assertEqual(ctx.exception.status, 503)
        self.provider.vector = [-1,0]
        self.assertEqual(self.index.search(query="Rechnung", budget=200)["mode"], "no_match")
        self.assertEqual(len(self.provider.batches), 1)

    @patch("skill_router.ollama.HTTPConnection")
    def test_local_requests(self, http):
        conn = http.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.side_effect = [b'{"embeddings":[[1, 0], [0, 1]]}', b'{"embeddings":[[0,1]]}']
        index = SkillIndex(ROWS, embedder=EmbeddingGemma())
        self.assertEqual(ids(index.search(query="Rechnung", budget=500)), ["b"])
        http.assert_called_with("127.0.0.1", 11434, timeout=30)
        requests = conn.request.call_args_list
        self.assertEqual(requests[0].args[:2], ("POST", "/api/embed"))
        self.assertEqual(json.loads(requests[0].args[2]), {
            "model": "embeddinggemma", "truncate": False,
            "input": ["title: Calendar | text: Schedule meetings", "title: Invoice | text: Read bills"]})
        self.assertEqual(json.loads(requests[1].args[2])["input"], ["task: search result | query: Rechnung"])
        self.assertEqual(conn.close.call_count, 2)

    @patch("skill_router.ollama.HTTPConnection")
    def test_provider_failure_is_private(self, http):
        http.return_value.request.side_effect = TimeoutError("private user text")
        index = SkillIndex(ROWS, embedder=EmbeddingGemma())
        with self.assertRaises(RouterError) as ctx:
            index.search(query="private user text", budget=100)
        self.assertNotIn("private", str(ctx.exception))
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(index.search(query="invoice", budget=100)["mode"], "bm25")
        http.return_value.close.assert_called_once()
