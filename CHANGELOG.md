# Changelog

## 0.4.0

- Add opt-in adaptive ranking for weak lexical matches. The existing defaults remain unchanged.
- Add a scoped SQLite document cache and async selection, search and routing methods.
- Measure multilingual retrieval, latency, Python allocations and cache reuse across processes.

### Embedding support developed in the 0.3.0 preview

- Add a pluggable synchronous embedding provider and an optional loopback Ollama adapter for EmbeddingGemma. Document vectors are built lazily and reused per authorized index.
- Add per-request `bm25`, `fallback`, `semantic` and `hybrid` ranking to Python, CLI and HTTP. Existing requests keep their previous defaults. The core still has no runtime dependencies.

## 0.2.0

First public version. Added host-defined rendering, custom budget units and asynchronous catalog providers. Includes a Python API, JSON CLI, local HTTP server, OpenAPI description, optional SKILL.md importer and reproducible lexical retrieval benchmark.

## 0.1.0

Local prototype with BM25, optional vector ranking, required and excluded IDs, and follow-up search.
