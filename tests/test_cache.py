# SPDX-License-Identifier: MIT
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

from skill_router import RouterError, SkillIndex
from skill_router.cache import CachedEmbedder


class CacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "cache" / "vectors.sqlite"
        self.docs = [("calendar-private", "Schedule meetings"), ("billing-private", "Read bills")]
        self.provider = Mock()
        self.provider.embed_documents.return_value = [[1, 0], [0, 1]]
        self.provider.embed_query.return_value = [0, 1]

    def cached(self, scope="scope-private", model="model-private"):
        return CachedEmbedder(self.provider, self.path, scope=scope, model=model)

    def test_reopen_order_dedup_and_privacy(self):
        wrapper = self.cached()
        self.assertFalse(self.path.exists())
        first = wrapper.embed_documents(self.docs + self.docs[:1])
        self.provider.embed_documents.assert_called_once_with(self.docs)
        second = self.cached().embed_documents(self.docs[::-1])
        self.assertEqual(second, [first[1], first[0]])
        self.provider.embed_documents.assert_called_once()
        for _ in range(2):
            wrapper.embed_query("personal-query")
        self.assertEqual(self.provider.embed_query.call_count, 2)
        data = self.path.read_bytes()
        for text in ("private", "Schedule meetings", "Read bills", "personal-query"):
            self.assertNotIn(text.encode(), data)
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o077, 0)

    def test_partial_invalidation_and_scope(self):
        self.cached().embed_documents(self.docs)
        self.cached(scope="tenant2").embed_documents(self.docs)
        self.cached(model="new-model").embed_documents(self.docs)
        self.assertEqual(self.provider.embed_documents.call_count, 3)
        self.provider.embed_documents.return_value = [[1, 2]]
        new = ("billing-private", "Create bills")
        self.cached().embed_documents([new, self.docs[0]])
        self.provider.embed_documents.assert_called_with([new])
        self.assertEqual(self.cached().embed_documents([new]), [(1, 2)])

    def test_failure_never_publishes_partial_batch(self):
        rows = [dict(id=n, name=n, description=d) for n, d in self.docs]
        for bad in ([[1, 1]], [[0, 1], [1]], [[1, 0], [1, 0], [1, 0]], [[1, 1], [0, 0]]):
            self.provider.embed_documents.return_value = bad
            with self.assertRaises(RouterError) as caught:
                SkillIndex(rows, embedder=self.cached()).search(query="unrelated", budget=200)
            self.assertEqual(caught.exception.code, "embedding_error")
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM skill_vectors_v1").fetchone(), (0,))

    def test_corrupt_entry_rebuilt(self):
        self.cached().embed_documents(self.docs)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE skill_vectors_v1 SET vector=?", (b"bad",))
        self.assertEqual(self.cached().embed_documents(self.docs), [(1, 0), (0, 1)])
        self.assertEqual(self.provider.embed_documents.call_count, 2)

    def test_concurrent_connections(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.cached().embed_documents(self.docs), range(12)))
        self.assertEqual(results, [[(1, 0), (0, 1)]] * 12)

    def test_scope_and_revision_required(self):
        for options in (dict(scope=" "), dict(model="")):
            with self.assertRaises(RouterError):
                self.cached(**options)
