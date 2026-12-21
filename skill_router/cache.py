# SPDX-License-Identifier: MIT
"""Opt-in, content-addressed SQLite cache for document embeddings only."""
import hashlib
import json
import os
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

from .core import Embedder, _normalize, _text


class CachedEmbedder:
    """Wrap a provider. Supply a stable scope and a revision-specific model key."""

    def __init__(self, provider: Embedder, path, *, scope: str, model: str):
        self._provider = provider
        self._path = Path(path)
        self._scope = _text(scope, "cache scope", 512)
        self._model = _text(model, "cache model", 512)

    def _key(self, document):
        raw = json.dumps([self._scope, self._model, *document], ensure_ascii=False,
                         separators=(",", ":")).encode()
        return hashlib.sha256(raw).digest()

    def embed_query(self, query):
        return self._provider.embed_query(query)

    def embed_documents(self, documents):
        if not documents:
            return []
        keys = [self._key(doc) for doc in documents]
        unique = dict(zip(keys, documents))
        # Create private files on POSIX. Never change permissions on existing files.
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.close(os.open(self._path, os.O_CREAT | os.O_WRONLY, 0o600))
        with closing(sqlite3.connect(self._path, timeout=10)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS skill_vectors_v1 "
                       "(key BLOB PRIMARY KEY, vector BLOB NOT NULL)")
            vectors = {}
            missing = {}
            for key, document in unique.items():
                row = db.execute("SELECT vector FROM skill_vectors_v1 WHERE key=?", (key,)).fetchone()
                if row is not None:
                    blob = row[0]
                    if isinstance(blob, bytes) and 0 < len(blob) <= 8192 * 8 and len(blob) % 8 == 0:
                        vector = struct.unpack(f"<{len(blob) // 8}d", blob)
                        try:
                            _normalize(vector)
                        except ValueError:
                            pass
                        else:
                            vectors[key] = vector
                            continue
                missing[key] = document
            if missing:
                # Do not hold a database write lock during inference.
                incoming = iter(self._provider.embed_documents(list(missing.values())))
                for key in missing:
                    vector = next(incoming)
                    _normalize(vector)
                    vectors[key] = tuple(vector)
                end = object()
                if next(incoming, end) is not end or len({len(v) for v in vectors.values()}) != 1:
                    raise ValueError("Invalid embedding batch")
                with db:
                    db.executemany("INSERT OR REPLACE INTO skill_vectors_v1 VALUES (?, ?)",
                                   ((k, struct.pack(f"<{len(vectors[k])}d", *vectors[k])) for k in missing))
        return [vectors[k] for k in keys]
