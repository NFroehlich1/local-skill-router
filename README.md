# Local Skill Router

[![Tests](https://github.com/NFroehlich1/local-skill-router/actions/workflows/tests.yml/badge.svg)](https://github.com/NFroehlich1/local-skill-router/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/NFroehlich1/local-skill-router/blob/main/LICENSE)

Local Skill Router selects the skill descriptions an agent can fit in its prompt. Give it a catalog, a query and a budget. If the whole catalog fits, it keeps the original order. Otherwise it ranks candidates locally and returns complete entries within the budget.

Use the Python API, JSON CLI or local HTTP server. The core runs on Python 3.9+ with no runtime dependencies.

## Why budget by size?

An agent asked to *read an invoice and export the totals to a spreadsheet* needs two capabilities. A list of ten PDF tools could use up the available space before the agent sees a spreadsheet tool. Even the size of a ten-item list depends on how much each author wrote.

We measured that variation on [SkillRet](https://huggingface.co/datasets/anonymous-ed-benchmark/SKILLRET). The 6,006 skills took **1,864,838 bytes** to render as IDs, names and descriptions. Across 4,392 synthetic queries, the top ten results averaged 3,779 bytes, yet **25.6% of those lists exceeded 4 KiB**.

We ran the same BM25 ranking under two selection rules. Complete coverage means every skill labeled for a query appeared in the first selection.

| Selection rule | Over 4 KiB | Complete coverage | Complete on multi-skill queries |
| --- | ---: | ---: | ---: |
| First 10 matches | 1,126 / 4,392 | 2,744 / 4,392 | 1,073 / 2,249 |
| Fit whole entries in 4 KiB | 0 / 4,392 | 2,809 / 4,392 | 1,124 / 2,249 |

The byte budget returned 11.5 entries on average. It covered all labels on 77 queries where the top ten missed some, and lost complete coverage on 12 others. **The practical guarantee is the size bound.** The extra coverage depends on the catalog and query. [Reproduce the benchmark and inspect the trade-offs](https://github.com/NFroehlich1/local-skill-router/blob/main/benchmarks/README.md).

## Architecture

![The host supplies authorized metadata. SkillIndex keeps a fitting catalog or ranks complete entries within budget. The host receives context and can search again for a new subtask.](https://raw.githubusercontent.com/NFroehlich1/local-skill-router/main/docs/architecture.png)

Build one index per authorization scope. The router selects metadata locally. Your application sends the rendered context to the model, checks permissions again and loads the chosen skill.

**Why keep a second search available?** At 4 KiB, 3,797 queries returned at least one labeled skill, but only 2,809 returned all of them. In 988 cases a useful first hit still left a gap. When the task moves from reading the invoice to exporting rows, the host can call `search` with the new subtask and exclude skills already handled.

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

The benchmark measures first-pass retrieval against synthetic queries and reference labels. An interchangeable skill may be missing from the labels. Every query has at least one reference skill. The experiment did not evaluate follow-up searches, vector ranking, end-to-end task success, latency or cost. The 4 KiB example uses UTF-8 bytes. Use your model's tokenizer for a token budget.

## Documentation

- [Python API, error handling and HTTP examples](https://github.com/NFroehlich1/local-skill-router/blob/main/docs/api.md)
- [OpenAPI 3.1 specification](https://github.com/NFroehlich1/local-skill-router/blob/main/openapi.json)
- [Examples for hosts, JavaScript, vectors and SKILL.md import](https://github.com/NFroehlich1/local-skill-router/tree/main/examples)
- [Contributing and running tests](https://github.com/NFroehlich1/local-skill-router/blob/main/CONTRIBUTING.md)
- [Changelog](https://github.com/NFroehlich1/local-skill-router/blob/main/CHANGELOG.md) · [MIT license](https://github.com/NFroehlich1/local-skill-router/blob/main/LICENSE)
