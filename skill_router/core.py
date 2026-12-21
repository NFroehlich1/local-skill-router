# SPDX-FileCopyrightText: 2026 NFroehlich1 and Local Skill Router contributors
# SPDX-License-Identifier: MIT
"""Index once per authorization scope. No execution, network or model required."""
import asyncio
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from threading import Lock
from typing import Awaitable, Callable, Iterable, Mapping, Optional, Protocol, Sequence, Union

_STOP = frozenset("""
a an the to from of on at by are you me my need i have has be it is or and how so do
as can we that for this in with want our should if when into no then what use about
all which i'm not but your will also would where there it's must each they their out
some these like its any just up
der die das den dem des ein eine einer einem einen eines ist sind für und oder von im
auf an mit am zu ich du mir wir bitte wie kann kannst soll als es aus bei um möchte
""".split())


class RouterError(ValueError):
    """Stable machine-readable errors shared by library, CLI and HTTP."""
    def __init__(self, message, code="invalid_request", status=400):
        super().__init__(message)
        self.code, self.status = code, status

    def payload(self):
        return {"error": {"code": self.code, "message": str(self)}}


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise RouterError("Duplicate JSON field")
        obj[key] = value
    return obj


def _invalid_number(_):
    raise RouterError("Non-finite JSON number")


def parse_json(data):
    try:
        return json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid_number)
    except RouterError:
        raise
    except (ValueError, RecursionError) as exc:
        raise RouterError("Malformed JSON") from exc


def read_catalog(path):
    """One JSON object per line, with optional blank lines."""
    with Path(path).open(encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            if line.strip():
                try:
                    yield parse_json(line)
                except RouterError as exc:
                    raise RouterError(f"Catalog line {number}: {exc}") from exc


def _text(value, field, maximum):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or re.search(r'[\ud800-\udfff]', value)):
        raise RouterError(f"{field} must be non-blank UTF-8 text of at most {maximum} characters")
    return value


def _terms(value):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold())
    return [word for word in words if len(word) > 1 and word not in _STOP]


def _normalize(vector):
    if not isinstance(vector, (list, tuple)) or not 1 <= len(vector) <= 8192:
        raise RouterError("Expected 1 to 8192 vector components")
    try:
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in vector):
            raise RouterError("Vector components must be finite numbers")
        norm = math.hypot(*vector)
    except OverflowError as exc:
        raise RouterError("Vector component out of range") from exc
    if not norm or not math.isfinite(norm):
        raise RouterError("Invalid vector norm")
    return tuple(x / norm for x in vector)


def _ids(value, field):
    if not isinstance(value, list) or len(value) > 10000:
        raise RouterError(f"{field} must be a list of up to 10000 IDs")
    return list(dict.fromkeys(_text(v, field, 512) for v in value))


class SkillProvider(Protocol):
    """Load only the catalog for the caller's current authorization scope."""

    def __call__(self) -> Awaitable[Iterable[Mapping]]:
        ...


_Vector = Union[list[float], tuple[float, ...]]


class Embedder(Protocol):
    """Use the same embedding space for metadata and queries."""

    def embed_documents(self, documents: Sequence[tuple[str, str]]) -> Iterable[_Vector]:
        """Return one vector per (name, description) pair, in input order."""
        ...

    def embed_query(self, query: str) -> _Vector:
        ...


class SkillIndex:
    """One catalog snapshot. Optional document vectors are cached per snapshot."""

    @classmethod
    async def from_provider(cls, provider: SkillProvider, **options):
        """Take one fresh snapshot. The provider owns authorization and caching."""
        return cls(await provider(), **options)

    def __init__(self, catalog: Iterable[Mapping], *,
                 count_tokens: Optional[Callable[[str], int]] = None,
                 min_similarity: float = 0.35,
                 min_coverage: float = 0.5,
                 embedder: Optional[Embedder] = None,
                 render_item: Optional[Callable[[Mapping], str]] = None,
                 measure: Optional[Callable[[str], int]] = None,
                 unit: Optional[str] = None):
        if type(min_similarity) not in (float, int) or not 0 <= min_similarity <= 1:
            raise RouterError("min_similarity must be between 0 and 1")
        if type(min_coverage) not in (float, int) or not 0 <= min_coverage <= 1:
            raise RouterError("min_coverage must be between 0 and 1")
        self._coverage = min_coverage
        self._minimum = min_similarity
        self._embedder = embedder
        self._vector_lock = Lock() if embedder is not None else None
        if measure is not None:
            if count_tokens is not None:
                raise RouterError("Choose either measure or count_tokens")
            self._unit = _text(unit, "unit", 64)
        elif unit is not None:
            raise RouterError("unit requires a custom measure")
        else:
            self._unit = "tokens" if count_tokens is not None else "utf8_bytes"
        self._counter = measure if measure is not None else count_tokens
        self._items, self._lines, self._vectors = {}, {}, {}
        lengths, terms = {}, defaultdict(list)
        dimension = None
        for pos, row in enumerate(catalog, 1):
            if not isinstance(row, Mapping) or set(row) - {"id", "name", "description", "vector"}:
                raise RouterError(f"Unexpected catalog fields at record {pos}")
            item = {key: _text(row.get(key), key, size)
                    for key, size in (("id", 512), ("name", 512), ("description", 32768))}
            sid = item["id"]
            if sid in self._items:
                raise RouterError(f"Duplicate ID at record {pos}")
            self._items[sid] = item
            if render_item is None:
                self._lines[sid] = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
            else:
                self._lines[sid] = _text(render_item(item.copy()), "rendered item", 1_048_576)
            if "vector" in row:
                if embedder is not None:
                    raise RouterError("Choose either an embedder or catalog vectors")
                vec = _normalize(row["vector"])
                if dimension is not None and dimension != len(vec):
                    raise RouterError("Inconsistent catalog vector dimensions")
                self._vectors[sid], dimension = vec, len(vec)
            bag = Counter(_terms(item["name"] + " " + item["description"]))
            lengths[sid] = sum(bag.values())
            for word, freq in bag.items():
                terms[word].append((sid, freq))

        n = len(self._items)
        self._dimension = dimension
        if self._vectors and len(self._vectors) != n:
            raise RouterError("Provide vectors for all skills or none")
        self._additive = self._counter is None or self._counter is len
        self._line_cost = {k: self._cost(v) for k, v in self._lines.items()} if self._additive else {}
        self._all = "\n".join(self._lines.values())
        self._all_cost = self._cost(self._all)
        average = sum(lengths.values()) / max(1, n) or 1
        self._postings = {}
        for word, pairs in terms.items():
            idf = math.log((n + 1) / (len(pairs) + 0.5))
            self._postings[word] = [
                (sid, idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * lengths[sid] / average)))
                for sid, freq in pairs
            ]

    def _cost(self, text):
        if not text:
            return 0
        if self._counter is None:
            return len(text.encode("utf-8"))
        cost = self._counter(text)
        if type(cost) is not int or cost <= 0:
            raise RouterError("Budget counter must return a positive integer", "counter_error", 500)
        return cost

    def _embed(self, query):
        # Publish a complete snapshot only. A failed batch can be retried.
        try:
            with self._vector_lock:
                if not self._vectors:
                    docs = [(s["name"], s["description"]) for s in self._items.values()]
                    rows = iter(self._embedder.embed_documents(docs))
                    vectors = {sid: _normalize(next(rows)) for sid in self._items}
                    end = object()
                    if next(rows, end) is not end or len({len(v) for v in vectors.values()}) != 1:
                        raise ValueError
                    self._vectors = vectors
            vector = _normalize(self._embedder.embed_query(query))
            if len(vector) != len(next(iter(self._vectors.values()))):
                raise ValueError
            return vector
        except Exception:
            # Do not expose provider messages, which may contain private text.
            raise RouterError("Embedding provider unavailable or invalid response",
                              "embedding_error", 503) from None

    def _lexical(self, terms, skip):
        scores = defaultdict(float)
        for term in sorted(terms):
            for sid, score in self._postings.get(term, ()):
                if sid not in skip:
                    scores[sid] += score
        return sorted(scores, key=lambda sid: (-scores[sid], sid))

    def _rank(self, query, vector, skip, ranking):
        terms = set(_terms(query)) if ranking != "semantic" else set()
        lexical = self._lexical(terms, skip)
        if ranking == "adaptive" and lexical:
            # Use distinct query terms, independent of catalog size and raw BM25 scores.
            top = self._items[lexical[0]]
            matched = terms.intersection(_terms(top["name"] + " " + top["description"]))
            if len(matched) / len(terms) >= self._coverage:
                return lexical, "bm25"
        if ranking == "bm25" or (ranking == "fallback" and lexical):
            return lexical, "bm25"
        if vector is None:
            if not any(sid not in skip for sid in self._items):
                return [], "bm25"
            vector = self._embed(query)
        semantic = {}
        for sid, doc in self._vectors.items():
            if sid not in skip:
                cosine = math.fsum(x * y for x, y in zip(doc, vector))
                if cosine >= self._minimum:
                    semantic[sid] = cosine
        dense = sorted(semantic, key=lambda sid: (-semantic[sid], sid))
        if ranking == "adaptive":
            if not dense:
                return lexical, "bm25"
            if not lexical:
                return dense, "semantic"
        if ranking not in ("hybrid", "adaptive"):
            return dense, "semantic"
        # Reciprocal rank fusion avoids comparing raw BM25 and cosine scales.
        fused = defaultdict(float)
        for matches in (lexical, dense):
            for rank, sid in enumerate(matches, 1):
                fused[sid] += 1 / (60 + rank)
        if ranking == "adaptive":
            # For a weak lexical match, prefer the semantic rank on equal RRF scores.
            position = {sid: i for i, sid in enumerate(dense)}
            return sorted(fused, key=lambda sid: (-fused[sid], position.get(sid, len(dense)), sid)), "hybrid"
        return sorted(fused, key=lambda sid: (-fused[sid], sid)), "hybrid"

    def select(self, **request):
        """Keep the full catalog if it fits. Rank only on overflow."""
        return self.route("select", request)

    def search(self, **request):
        """Always rank, e.g. for a new subtask."""
        return self.route("search", request)

    async def aselect(self, **request):
        """Run selection, including blocking model and cache I/O, off the event loop."""
        return await self.aroute("select", request)

    async def asearch(self, **request):
        """Run ranked search off the event loop."""
        return await self.aroute("search", request)

    async def aroute(self, action, request):
        """Async equivalent of route using the event loop's thread pool."""
        return await asyncio.to_thread(self.route, action, request)

    def route(self, action, request):
        keys = {"query", "budget", "required_ids", "exclude_ids", "limit", "query_vector", "ranking"}
        if action not in ("select", "search") or not isinstance(request, dict) or set(request) - keys:
            raise RouterError("Expected a select/search request with supported fields")
        query = _text(request.get("query"), "query", 16384)
        budget = request.get("budget")
        limit = request.get("limit", max(1, len(self._items)))
        if type(budget) is not int or not 1 <= budget <= 16_777_216:
            raise RouterError("budget must be an integer between 1 and 16777216")
        if type(limit) is not int or limit < 1:
            raise RouterError("limit must be a positive integer")
        required = _ids(request.get("required_ids", []), "required_ids")
        exclude = set(_ids(request.get("exclude_ids", []), "exclude_ids"))
        if exclude.intersection(required):
            raise RouterError("Required and excluded IDs overlap")
        if any(sid not in self._items for sid in required):
            raise RouterError("Required skill unavailable", "skill_unavailable", 404)
        vector = None
        if "query_vector" in request:
            if self._embedder is not None:
                raise RouterError("Choose either an embedder or a query vector")
            vector = _normalize(request["query_vector"])
            if len(vector) != self._dimension:
                raise RouterError("No compatible catalog vectors", "vector_mismatch", 422)
        default = "hybrid" if vector is not None else "bm25"
        if self._embedder is not None:
            default = "fallback"
        ranking = request.get("ranking", default)
        if ranking not in ("bm25", "hybrid", "semantic", "fallback", "adaptive"):
            raise RouterError("Unknown ranking strategy")
        if ranking != "bm25" and vector is None and self._embedder is None:
            raise RouterError("Ranking requires an embedder or query vector", "vector_mismatch", 422)

        def result(ids, mode, context, used, candidates):
            return {"mode": mode, "skills": [self._items[sid].copy() for sid in ids],
                    "context": context, "used": used, "budget": budget,
                    "unit": self._unit,
                    "candidate_count": candidates, "truncated": len(ids) < candidates}

        if action == "select":
            if not exclude:
                available, context, used = self._items, self._all, self._all_cost
            else:
                available = [sid for sid in self._items if sid not in exclude]
                context = "\n".join(self._lines[sid] for sid in available)
                used = self._cost(context)
            if used <= budget and len(available) <= limit:
                return result(available, "catalog" if available else "empty", context, used, len(available))

        chosen = list(required)
        lines = [self._lines[sid] for sid in chosen]
        used = self._cost("\n".join(lines))
        if used > budget or len(chosen) > limit:
            raise RouterError("Required skills exceed budget or limit", "required_overflow", 422)
        # If pins use every slot, avoid calling a provider just to count extra matches.
        if self._embedder is not None and (used == budget or len(chosen) == limit):
            ranking = "bm25"
        ranked, mode = self._rank(query, vector, exclude.union(required), ranking)
        candidates = len(ranked) + len(required)
        for sid in ranked:
            if len(chosen) >= limit or used == budget:
                break
            line = self._lines[sid]
            # Recount the actual joined string for boundary-sensitive tokenizers.
            cost = (used + self._line_cost[sid] + int(bool(lines)) if self._additive
                    else self._cost("\n".join(lines + [line])))
            if cost <= budget:
                chosen.append(sid)
                lines.append(line)
                used = cost
        if not chosen:
            mode = "budget_too_small" if candidates else "no_match"
        return result(chosen, mode, "\n".join(lines), used, candidates)
