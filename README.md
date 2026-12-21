# Local Skill Router

[![Tests](https://github.com/NFroehlich1/local-skill-router/actions/workflows/tests.yml/badge.svg)](https://github.com/NFroehlich1/local-skill-router/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/NFroehlich1/local-skill-router/blob/main/LICENSE)

Give an agent the skill descriptions that fit its prompt. **Local Skill Router** ranks authorized metadata, measures the text the agent will receive and returns whole entries within a byte or token budget. It runs on Python 3.9+ without required packages or a model.

## Why a size budget?

Suppose the request is *“Export PDF invoice totals.”* The first two keyword matches are an invoice reader and an audit tool. Together they take 233 bytes, exceeding the 180 bytes available. The router skips the longer audit entry and fits the reader and CSV writer in **170 bytes**.

![The first two matches consume 233 bytes. A 180-byte budget selects the 91-byte reader and 78-byte writer with one newline.](https://raw.githubusercontent.com/NFroehlich1/local-skill-router/main/docs/selection.png)

## Try the example

Install from GitHub in a virtual environment.

```sh
python -m pip install "git+https://github.com/NFroehlich1/local-skill-router.git@main"
```

```python
import json
from skill_router import SkillIndex

catalog = [
    {"id": "pdf", "name": "Invoice reader",
     "description": "Extract invoice totals from PDF files."},
    {"id": "audit", "name": "Invoice audit",
     "description": "Check invoice totals against the original PDF and flag discrepancies for manual review."},
    {"id": "csv", "name": "CSV writer",
     "description": "Export rows to a spreadsheet."},
]
index = SkillIndex(catalog)
query = "Export PDF invoice totals"

top_two = index.search(query=query, budget=500, limit=2)
assert top_two["used"] == 233
assert [s["id"] for s in top_two["skills"]] == ["pdf", "audit"]

result = index.select(query=query, budget=180)
assert result["used"] == len(result["context"].encode("utf-8")) <= 180
print(json.dumps({"ids": [s["id"] for s in result["skills"]], "bytes": result["used"]}))
```

```json
{"ids": ["pdf", "csv"], "bytes": 170}
```

Put `result["context"]` in the prompt. The default renderer writes one compact JSON object per line. The budget covers this text, including the newline between entries. Reserve room separately for tools, conversation history and model output. To count model tokens, [supply a tokenizer](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/api.md#counting-and-ranking).

## How often does a fixed count overflow?

On [SkillRet](https://huggingface.co/datasets/anonymous-ed-benchmark/SKILLRET), the top ten matches averaged 3,779 bytes across 4,392 synthetic queries and 6,006 skills. **1,126 selections (25.6%) exceeded 4 KiB.** Using the same BM25 ranking with a 4 KiB cap kept every selection within budget.

![Sorted sizes for the top ten and the capped list. Only the capped list covered every labeled skill on 77 queries. Only the top ten did so on 12.](https://raw.githubusercontent.com/NFroehlich1/local-skill-router/main/docs/budget-results.png)

The budgeted list averaged 11.5 entries. It included every labeled skill on 2,809 requests, up from 2,744. The size limit is guaranteed. The coverage gain depends on the catalog and query. [Reproduce the paired comparison](https://github.com/NFroehlich1/local-skill-router/blob/main/benchmarks/README.md).

## Choosing a search strategy

Start with **BM25** for literal names and shared keywords. With an embedding provider, you can also match related concepts across languages. For example, “Make this picture narrower” matched “Make a snapshot” in a database backup description. Adaptive search recognized the weak word overlap and ranked the photo resizer first.

| `ranking` | When the router uses embeddings |
| --- | --- |
| `bm25` | Never. Default without a provider or query vector. |
| `fallback` | When no eligible lexical match exists. Default with a provider. |
| `adaptive` | When there is no match or the top match covers less than half the distinct query terms. Set `min_coverage` to change the threshold. |
| `semantic` | Every ranked request, using cosine similarity alone. |
| `hybrid` | Every ranked request, combining cosine and BM25 ranks. Default with an explicit query vector. |

![Adaptive and hybrid retrieval each covered 56 of 60 requests in the top three. They embedded 61 and 72 queries respectively. Fallback covered 52 and embedded 42.](https://raw.githubusercontent.com/NFroehlich1/local-skill-router/main/docs/adaptive-results.png)

In this small test, adaptive search covered **four more requests than fallback** and embedded **11 fewer queries than hybrid**. Hybrid ranked the correct single target first in 43 of 48 cases, adaptive in 42. The test used 16 English skills and 18 hand-written intents translated into English, German, Spanish and French. Each language included three negative controls. Three of the four gains were translations of the same request. [See the cases, latency and memory measurements](https://github.com/NFroehlich1/local-skill-router/blob/main/benchmarks/retrieval.md).

## Integrate with your agent

Build one index per authorization scope. `select` keeps the original order if the eligible catalog fits. `search` always ranks. Use it again for a new subtask, passing `exclude_ids` for work already covered. Pin known skills with `required_ids`. The host checks permissions again and loads the chosen instructions. The router never executes skills.

[Architecture diagram](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/architecture.png) · [API reference](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/api.md) · [OpenAPI specification](https://github.com/NFroehlich1/local-skill-router/blob/main/openapi.json) · [Host examples](https://github.com/NFroehlich1/local-skill-router/tree/main/examples)

### Local CLI and HTTP

From a checkout, try the German sample catalog with BM25.

```sh
echo '{"query":"Excel PDF","budget":300}' | python -m skill_router select examples/catalog.jsonl
```

For local semantic search, run Ollama on `127.0.0.1:11434` with `embeddinggemma` installed. The router never downloads a model.

```sh
echo '{"query":"Schedule a meeting","ranking":"adaptive","budget":190}' | python -m skill_router search examples/catalog.jsonl --embeddinggemma
```

For a long-running integration, use the [authenticated loopback server](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/api.md#cli-and-local-http). The [provider protocol](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/api.md#embedding-providers) also accepts a custom embedding model.

### Reuse document vectors after a restart

`CachedEmbedder` stores document vectors in a private SQLite file. On the first semantic request it computes only the missing entries. Each semantic lookup still embeds the query. Async methods run blocking work in a thread pool.

```python
from skill_router import SkillIndex
from skill_router.cache import CachedEmbedder
from skill_router.ollama import EmbeddingGemma

def make_index(authorized_catalog, path, scope, revision):
    model = CachedEmbedder(EmbeddingGemma(), path, scope=scope, model=revision)
    return SkillIndex(authorized_catalog, embedder=model, min_coverage=0.5)

async def find(index, query):
    return await index.asearch(query=query, ranking="adaptive", budget=512, limit=3)
```

Use a separate scope per permission boundary. Change the revision when the model or embedding format changes. The optional cache is unencrypted. [Read the cache and concurrency guidance](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/api.md#persistent-document-cache).

![First search in three pairs of new Python processes. Median time was 253.34 ms for an empty cache and 13.50 ms when reusing document vectors.](https://raw.githubusercontent.com/NFroehlich1/local-skill-router/main/docs/cache-restart.png)

Each dot represents one process. Filled dots mark the medians. The measured interval includes index construction and one semantic lookup with the model already warm. All three pairs returned identical skill IDs. The second process in each pair recomputed zero document vectors. [View the restart and scaling experiments](https://github.com/NFroehlich1/local-skill-router/blob/main/benchmarks/retrieval.md#persistence-and-scaling).

[Contributing](https://github.com/NFroehlich1/local-skill-router/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/NFroehlich1/local-skill-router/blob/main/CHANGELOG.md) · [MIT license](https://github.com/NFroehlich1/local-skill-router/blob/main/LICENSE)
