# API reference

## Catalog

Pass an iterable of mappings to `SkillIndex`. The CLI and server read one JSON object per line with `read_catalog(path)`. Each row has a unique `id`, a `name` and a `description`. IDs and names allow up to 512 characters each. Descriptions allow up to 32,768. All three must contain non-whitespace text. Names may repeat. Extra fields are rejected.

```json
{"id":"billing:pdf","name":"PDF reader","description":"Extract totals from invoices."}
```

An optional `vector` is a nonzero array of 1–8,192 finite numbers. Supply a vector of the same dimension and embedding space for every row, or omit all vectors. Vectors never appear in the output.

For a dynamic catalog, pass an async callable to `await SkillIndex.from_provider(provider, **options)`. It takes no arguments and returns an iterable when awaited. Each call builds a fresh snapshot. Capture the current authorization scope in the provider. Rebuild when the catalog or permissions change.

## Requests

`index.select(**request)` keeps the full eligible catalog when possible. `index.search(**request)` always ranks. `index.route(action, request)` accepts a dictionary and the action string `select` or `search`.

| Field | Contract |
| --- | --- |
| `query` | Required, nonblank text up to 16,384 characters. |
| `budget` | Required integer from 1 to 16,777,216. Applies to the returned context alone. |
| `limit` | Optional positive maximum number of entries. |
| `required_ids` | Optional list of IDs that must appear. Duplicate IDs count once. |
| `exclude_ids` | Optional list of IDs to skip. Unknown excluded IDs are harmless. |
| `query_vector` | Optional vector for a precomputed catalog. Omit when an embedder is configured. |
| `ranking` | Optional `bm25`, `fallback`, `adaptive`, `semantic` or `hybrid`. See [embedding providers](#embedding-providers). |

The two ID lists each allow up to 10,000 entries and cannot overlap. In ranked mode, required entries appear first, in caller order. Full-catalog mode preserves input order. Resolve user references to authorized IDs in the host.

## Responses and failure modes

- `skills` returns copies of the selected metadata. `context` contains the same selection rendered for the prompt. Default rendering is compact JSON, one record per line.
- `unit`, `used` and `budget` describe the rendered string. Reserve room separately for instructions, history, tool schemas and model output.
- `candidate_count` includes required entries before packing. `truncated` indicates that the budget or limit omitted at least one candidate. A false value says nothing about relevant skills missed by retrieval.
- `mode` is `catalog`, `empty`, `bm25`, `hybrid`, `semantic`, `no_match` or `budget_too_small`. With `empty` there are no eligible entries in the full catalog path. With `no_match` try another query. With `budget_too_small` increase the budget or shorten the renderer.

Python raises `RouterError` with a stable `code` and an HTTP `status`. The CLI reports errors as JSON on stderr and exits with status 2. HTTP error bodies use `{"error":{"code":"...","message":"..."}}`. A missing required ID returns `skill_unavailable` (404). Required entries exceeding budget or limit return `required_overflow` (422). Incompatible vectors return `vector_mismatch` (422). Malformed input normally returns `invalid_request` (400).

## Counting and ranking

The default counter measures UTF-8 bytes. A `render_item` callback receives a metadata copy and returns nonblank text. A newline joins adjacent items. To supply your own unit, pass both `measure` and `unit`. Alternatively pass `count_tokens` alone. Custom counters must be deterministic, thread-safe and return a positive integer for nonempty text. Custom counters other than `len` remeasure the joined prefix at each packing step, which can be costly for large candidate sets.

```python
import tiktoken
from skill_router import SkillIndex

codec = tiktoken.get_encoding("o200k_base")
index = SkillIndex(
    [{"id": "csv", "name": "CSV", "description": "Write rows."}],
    count_tokens=lambda text: len(codec.encode_ordinary(text)),
)
result = index.search(query="write CSV", budget=80)
assert result["used"] == len(codec.encode_ordinary(result["context"]))
```

The default tokenizer for lexical matching case-folds NFKC-normalized text and splits on punctuation, underscores and spaces. It discards one-character terms and a fixed English and German stopword list. It does not stem or translate words. BM25 uses k1 = 1.2 and b = 0.75. Ties are resolved by skill ID. Hybrid ranking sums 1 / (60 + rank) across lexical and cosine lists. `min_similarity` defaults to 0.35 and filters the cosine list only. Tune it on representative examples. [The vector example](../examples/hybrid.py) uses artificial inputs. For automatic vectors, configure an embedding provider.

## Embedding providers

Set `SkillIndex(catalog, embedder=provider)` in Python or start the local server with `--embeddinggemma`. The CLI accepts the same flag on `search` and `select`. No request can choose a server address or model. The built-in `skill_router.ollama.EmbeddingGemma(port=11434, timeout=30)` posts to the loopback Ollama `/api/embed` endpoint with the installed `embeddinggemma` model. It sends batches of up to 32 documents, uses distinct document and query prefixes and disables truncation. Check that metadata fits the model's input window.

| Request `ranking` | When ranking is needed |
| --- | --- |
| `bm25` | Use lexical matches only. This is the default without an embedder or query vector. |
| `fallback` | Use BM25 when any eligible term matches, otherwise try semantic search. Default with a configured embedder. |
| `adaptive` | Search semantically on missing or weak lexical matches. |
| `semantic` | Rank by cosine similarity alone. |
| `hybrid` | Fuse BM25 and cosine ranks. This remains the default with an explicit query vector. |

The last four strategies need a provider or compatible catalog and query vectors. Choose one vector source per index. A request with `ranking="fallback"` reports the actual ranking in `mode`, either `bm25` or `semantic`, unless an empty-result mode applies. Filtering happens before the fallback decision. Required IDs are pinned separately. An oversized lexical hit does not trigger a second search. If required IDs consume the budget or limit, an automatic provider is skipped and additional candidates are counted lexically. A fitting `select` returns the full eligible catalog without ranking.

To implement the `skill_router.Embedder` protocol, supply two synchronous methods.

- `embed_documents(documents)` receives ordered `(name, description)` pairs from the entire authorized snapshot. Return one list or tuple of finite numbers per pair in the same order.
- `embed_query(query)` receives the raw query. Return one list or tuple from the same embedding space. Query calls may run concurrently.

The first vector lookup builds an in-memory cache per index under a lock. A failed document batch leaves the cache empty for retry. Query vectors are never cached. A one-shot CLI invocation rebuilds the index each time. Prefer a long-lived Python index or local server for repeated lookups. Use a trusted provider and rebuild when permissions, metadata or the embedding model change. Exclusions affect ranking only and do not restrict which documents the provider sees.

Provider timeouts, invalid results and dimension changes raise `RouterError` with code `embedding_error` (HTTP 503). The response omits the provider's error text. The host may retry with `ranking="bm25"` to avoid inference. Tune `min_similarity` on both matching and unrelated queries before deployment.

### Adaptive ranking

Pass `ranking="adaptive"` to `search` or `select`. After exclusions and pins, take the highest-ranked lexical item. Its coverage is the fraction of distinct query terms found in its name or description, using the same normalization and stopword filtering as BM25. A coverage at or above `min_coverage` (default 0.5, inclusive range 0 through 1) keeps BM25. The threshold is a routing heuristic. It does not estimate the probability of a correct match.

With no lexical candidates the router uses cosine similarity. With a weak candidate it runs both methods and uses reciprocal rank fusion, preferring the higher semantic rank for equal fused scores. If no vector clears `min_similarity`, it keeps the lexical results. A query with no usable terms takes the semantic path. The result reports the ranking actually used in `mode`. Set `--min-coverage` on the CLI or server and include `"ranking":"adaptive"` in the JSON request. Strong lexical matches can still be wrong, especially on short queries. A long request with several subtasks can trigger inference even when the right skills were already visible.

### Persistent document cache

`skill_router.cache.CachedEmbedder(provider, path, scope=..., model=...)` wraps any synchronous embedder. Set both keys in the trusted host. Choose a distinct scope for each permission boundary. Supply the exact provider, model revision and document formatting version in the model key. Changing the key prevents stale vector reuse, including for updates with unchanged vector dimensions. The wrapper cannot detect an in-place model replacement under an unchanged key.

The SQLite file is created on first use. Keys are digests of scope, model key, skill name and description. Duplicate documents share one vector. Changing one description embeds only that document again. Reloading a subset reads only the requested keys. Inserts are committed as a batch after validation. Concurrent processes can independently compute the same cache miss. No raw catalog text or queries are written by the wrapper. Queries still go to the provider on each semantic request.

Store the file in a private, trusted application directory. Treat vectors as sensitive derived data. Existing files retain their permissions. The cache is unencrypted and has no automatic expiry. Use separate files for scopes that require separate deletion or retention policies. To purge a cache, stop all clients and remove the dedicated cache file and any SQLite sidecars. The next use rebuilds it. Cache failures surface as `embedding_error` through the index.

Example for a trusted local checkout, with a sample scope and model label that the operator should replace when deploying.

```sh
echo '{"query":"Schedule a meeting","ranking":"adaptive","budget":190}' | \
  python -m skill_router search examples/catalog.jsonl --embeddinggemma \
    --cache data/demo.sqlite --cache-scope demo-user --cache-model embeddinggemma-v1
```

### Async hosts

Use `await index.aselect(**request)`, `await index.asearch(**request)` or `await index.aroute(action, request)`. They run the same synchronous pipeline in the event loop's worker pool using `asyncio.to_thread`. A lock coordinates first-time document initialization per index. The provider must support concurrent query calls. Use an application semaphore for bounded concurrency when needed. Cancelling the waiting coroutine cannot interrupt an already running provider call. Set a provider timeout. Async methods keep the event loop responsive and do not batch requests or promise faster CPU ranking.

## CLI and local HTTP

From a checkout, install optional integrations with `python -m pip install '.[tokens,markdown]'`. The CLI supports `--encoding o200k_base` and `--encoding cl100k_base`. The first tokenizer use may download a vocabulary. For offline use, populate the cache first. The optional importer reads the YAML header of trusted SKILL.md files in a preauthorized directory. Only the first 65,536 characters are scanned.

```sh
python -m examples.import_skills /path/to/skills > catalog.jsonl
echo '{"query":"invoices","budget":256}' | python -m skill_router search catalog.jsonl --encoding o200k_base
```

For the HTTP example, use a POSIX shell in the repository root. The server and client must share a token. Keep it out of client-side web code and source control.

```sh
export SKILL_ROUTER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m skill_router serve examples/catalog.jsonl --port 8765 &
router_pid=$!
sleep 1
curl --fail --silent --show-error http://127.0.0.1:8765/v1/select \
  -H "Authorization: Bearer $SKILL_ROUTER_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"Excel PDF","budget":300}'
node examples/client.mjs
kill "$router_pid"
unset SKILL_ROUTER_TOKEN
```

Both `POST /v1/select` and `POST /v1/search` accept the request fields above. Use UTF-8 JSON with Content-Length and a body of at most 1 MiB. A server has one static authorization scope. Anyone with the token can request its full catalog. Use separate instances for separate scopes, or call the Python library with a per-user index. The server binds to 127.0.0.1 for trusted local integrations. Keep it off the public internet.
