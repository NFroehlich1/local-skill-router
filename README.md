# Local Skill Router

[![Tests](https://github.com/NFroehlich1/local-skill-router/actions/workflows/tests.yml/badge.svg)](https://github.com/NFroehlich1/local-skill-router/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/NFroehlich1/local-skill-router/blob/main/LICENSE)

Give an agent a catalog of skills and a budget for the prompt. **Local Skill Router keeps the entire catalog when it fits.** When it overflows, the router ranks skill names and descriptions locally and returns complete entries that fit the budget.

The core runs on Python 3.9+ with no runtime dependencies. You can use it from Python, pipe JSON into the CLI, or call a local HTTP server. Your application owns permissions, loads instructions and executes skills.

## Try it

Install from the GitHub repository in a virtual environment.

```sh
python -m pip install "git+https://github.com/NFroehlich1/local-skill-router.git@main"
```

Suppose an agent has 100 bytes for skill metadata. The user wants to read an invoice now and may need a spreadsheet later.

```python
from skill_router import SkillIndex

catalog = [
    {"id": "pdf", "name": "PDF reader", "description": "Extract invoice totals from PDFs."},
    {"id": "csv", "name": "CSV writer", "description": "Export rows to a spreadsheet."},
    {"id": "cal", "name": "Calendar", "description": "Find open meeting slots."},
]
index = SkillIndex(catalog)

first = index.select(query="Read PDF invoice totals", budget=100)
assert first["mode"] == "bm25"
assert [s["id"] for s in first["skills"]] == ["pdf"]
assert len(first["context"].encode("utf-8")) == first["used"] <= 100
print(first["context"])

later = index.search(
    query="Export rows to a spreadsheet",
    budget=100,
    exclude_ids=[s["id"] for s in first["skills"]],
)
assert [s["id"] for s in later["skills"]] == ["csv"]
```

The first call prints one complete record.

```json
{"id":"pdf","name":"PDF reader","description":"Extract invoice totals from PDFs."}
```

Use **only `context`** for the catalog portion of the prompt. The rest of the response gives the host structured metadata and budget accounting. The default unit is UTF-8 bytes, including the newlines between entries. For tokens, supply a tokenizer or use the optional `tokens` extra.

## Choosing an operation

| Operation | Use it when | Selection |
| --- | --- | --- |
| `select` | Preparing a model request | Keep input order if all eligible entries fit the budget and optional limit. Otherwise rank them. |
| `search` | A subtask needs a different skill | Always rank against the query, even for a small catalog. |

Both methods accept `required_ids` for explicitly requested skills. If a required skill is unavailable or cannot fit, the call raises `RouterError`. An empty ranked selection distinguishes `no_match` from `budget_too_small`.

### Match the host's prompt format

You can measure the same text the agent will receive. This example counts characters, including separators.

```python
from skill_router import SkillIndex

rows = [{"id": "pdf", "name": "PDF", "description": "Read invoices"}]
index = SkillIndex(
    rows,
    render_item=lambda skill: f"- {skill['name']}: {skill['description']}",
    measure=len,
    unit="characters",
)
result = index.select(query="invoice", budget=32)
assert result["context"] == "- PDF: Read invoices"
assert result["used"] == len(result["context"])
```

### Run from a checkout

```sh
git clone https://github.com/NFroehlich1/local-skill-router.git
cd local-skill-router
echo '{"query":"Excel PDF","budget":300}' | python -m skill_router select examples/catalog.jsonl
python -m examples.host
```

The sample catalog is in German. The CLI reads one JSON request from standard input and prints one JSON response.

## How retrieval works

1. Build an index from the metadata the current user may access.
2. Reserve room for required skills and exclude entries the caller already handled.
3. When ranking is needed, score names and descriptions with BM25. Optional host-supplied vectors add cosine similarity through reciprocal rank fusion.
4. Add whole entries in rank order. Skip an oversized entry and try the next one. Return the rendered context and its measured size.

The router never runs a skill. Recheck authorization before loading an instruction body. Treat metadata as untrusted data. A high-ranked match can still miss another skill required by the same task, so keep follow-up search available.

## What the benchmark measures

On the [SkillRet](https://huggingface.co/datasets/anonymous-ed-benchmark/SKILLRET) test split, the lexical router searched 6,006 public skills for 4,392 synthetic queries. At 4,096 bytes, **3,797** queries returned at least one labeled skill and **2,809** returned all labeled skills. For queries requiring multiple skills, **1,124 of 2,249** had complete coverage.

These figures measure initial retrieval. They do not establish end-to-end task success, latency improvements or model cost savings. See the [reproduction instructions and baseline](https://github.com/NFroehlich1/local-skill-router/blob/main/benchmarks/README.md).

## Documentation

- [Python API, error handling and HTTP examples](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/api.md)
- [OpenAPI 3.1 specification](https://github.com/NFroehlich1/local-skill-router/blob/main/openapi.json)
- [Examples for hosts, JavaScript, vectors and SKILL.md import](https://github.com/NFroehlich1/local-skill-router/tree/main/examples)
- [Contributing and running tests](https://github.com/NFroehlich1/local-skill-router/blob/main/CONTRIBUTING.md)
- [Changelog](https://github.com/NFroehlich1/local-skill-router/blob/main/CHANGELOG.md) · [MIT license](https://github.com/NFroehlich1/local-skill-router/blob/main/LICENSE)
