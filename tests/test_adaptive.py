# SPDX-License-Identifier: MIT
import asyncio
import math
import threading
import unittest
from unittest.mock import Mock

from skill_router import RouterError, SkillIndex

ROWS = [{"id": "a", "name": "Report", "description": "List changes"},
        {"id": "b", "name": "Translator", "description": "Translate text"}]


def provider():
    mock = Mock()
    mock.embed_documents.return_value = [[1, 0], [0, 1]]
    mock.embed_query.return_value = [0, 1]
    return mock


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.model = provider()
        self.idx = SkillIndex(ROWS, embedder=self.model)

    def test_weak_hit_and_control(self):
        query = "Report into Italian language"
        before = self.idx.search(query=query, budget=200)
        self.assertEqual(before["mode"], "bm25")
        self.assertFalse(self.model.mock_calls)
        after = self.idx.search(query=query, budget=200, ranking="adaptive")
        self.assertEqual(after["mode"], "hybrid")
        self.assertEqual([s["id"] for s in after["skills"]], ["b", "a"])
        self.assertLessEqual(after["used"], 200)

    def test_boundary_and_unique_terms(self):
        for query in ("Report", "Report Italian Italian", "Report Italian"):
            result = self.idx.search(query=query, budget=200, ranking="adaptive")
            self.assertEqual(result["mode"], "bm25")
        self.assertFalse(self.model.mock_calls)
        strict = SkillIndex(ROWS, embedder=self.model, min_coverage=0.51)
        result = strict.search(query="Report Italian", budget=200, ranking="adaptive")
        self.assertEqual(result["mode"], "hybrid")

    def test_weak_match_still_used_if_cosine_below_cutoff(self):
        self.model.embed_query.return_value = [-1, 0]
        r = self.idx.search(query="Report Italian language", ranking="adaptive", budget=200)
        self.assertEqual((r["mode"], r["skills"]), ("bm25", ROWS[:1]))

    def test_missing_and_excluded(self):
        r = self.idx.search(query="report", ranking="adaptive", exclude_ids=["a"], budget=200)
        self.assertEqual((r["mode"], r["skills"]), ("semantic", ROWS[1:]))
        r = self.idx.search(query="Report Italian language", ranking="adaptive",
                            exclude_ids=["b"], budget=200)
        self.assertEqual(r["skills"], ROWS[:1])

    def test_precomputed_and_validation(self):
        rows = [dict(row, vector=v) for row, v in zip(ROWS, [[1, 0], [0, 1]])]
        result = SkillIndex(rows).search(query="Report Italian language", budget=200,
                                         limit=1, ranking="adaptive", query_vector=[0, 1])
        self.assertEqual(result["skills"], ROWS[1:])
        for invalid in [math.nan, -0.01, 1.01, None, True, "0.2"]:
            with self.assertRaises(RouterError):
                SkillIndex(ROWS, min_coverage=invalid)
        with self.assertRaises(RouterError):
            SkillIndex(ROWS).search(query="Report", ranking="adaptive", budget=100)


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_loop_stays_responsive_during_inference(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        model = provider()

        def delayed(query):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(4):
                raise TimeoutError
            return [0, 1]

        model.embed_query.side_effect = delayed
        index = SkillIndex(ROWS, embedder=model)
        task = asyncio.create_task(index.asearch(query="Italian", budget=200))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            self.assertFalse(task.done())
            result = await index.aselect(query="Report", budget=200)
            self.assertEqual(result["mode"], "catalog")
        finally:
            release.set()
        self.assertEqual((await task)["skills"], ROWS[1:])

    async def test_concurrent_parity_and_errors(self):
        model = provider()
        index = SkillIndex(ROWS, embedder=model)
        options = dict(query="Report Italian language", ranking="adaptive", budget=200)
        batch = await asyncio.gather(*(index.aroute("search", options) for _ in range(8)))
        self.assertEqual(batch, [index.search(**options)] * 8)
        model.embed_documents.assert_called_once()
        with self.assertRaises(RouterError) as failed:
            await index.aselect(query="Italian", budget=0)
        self.assertEqual(failed.exception.code, "invalid_request")
