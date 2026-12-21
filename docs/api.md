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
| `query_vector` | Optional vector in the catalog embedding space. Enables hybrid ranking when ranking is needed. |

The two ID lists each allow up to 10,000 entries and cannot overlap. In ranked mode, required entries appear first, in caller order. Full-catalog mode preserves input order. Resolve user references to authorized IDs in the host.

## Responses and failure modes

- `skills` returns copies of the selected metadata. `context` contains the same selection rendered for the prompt. Default rendering is compact JSON, one record per line.
- `unit`, `used` and `budget` describe the rendered string. Reserve room separately for instructions, history, tool schemas and model output.
- `candidate_count` includes required entries before packing. `truncated` indicates that the budget or limit omitted at least one candidate. A false value says nothing about relevant skills missed by retrieval.
- `mode` is `catalog`, `empty`, `bm25`, `hybrid`, `no_match` or `budget_too_small`. With `empty` there are no eligible entries in the full catalog path. With `no_match` try another query. With `budget_too_small` increase the budget or shorten the renderer.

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

The default tokenizer for lexical matching case-folds NFKC-normalized text and splits on punctuation, underscores and spaces. It discards one-character terms and a fixed English and German stopword list. It does not stem or translate words. BM25 uses k1 = 1.2 and b = 0.75. Ties are resolved by skill ID. Hybrid ranking sums 1 / (60 + rank) across lexical and cosine lists. `min_similarity` defaults to 0.35 and filters the cosine list only. Tune it on representative examples. [The vector example](../examples/hybrid.py) uses artificial inputs. The library does not generate embeddings.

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
