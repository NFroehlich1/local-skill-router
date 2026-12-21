# Retrieval benchmarks

[Adaptive retrieval, latency, memory and cache reuse](retrieval.md) uses an optional local model and includes the per-query results. The lexical benchmark below runs offline.

## Reproducing the lexical retrieval benchmark

The [SkillRet](https://github.com/skillretbenchmark/SKILLRET) evaluation split contains 6,006 public skill descriptions, 4,392 synthetic requests and 7,187 positive labels. Each request has one to three reference skills. We use the [dataset](https://huggingface.co/datasets/anonymous-ed-benchmark/SKILLRET) at revision `2952a620e1ed7cd7037934d96ac918f44da03e1e` (v1.1-review). Data files are excluded from this repository.

Run from a checkout with Python 3.9+ and curl. The script checks all three SHA-256 digests before using each file. It reads skill names and descriptions as text, runs no skill code and needs no model.

```sh
mkdir -p data
curl -fLsS 'https://huggingface.co/datasets/anonymous-ed-benchmark/SKILLRET/resolve/2952a620e1ed7cd7037934d96ac918f44da03e1e/data/{qrels,queries,skills}/test.jsonl' -o 'data/#1.jsonl'
python -m benchmarks.skillret data --output data/results.json
diff -u benchmarks/results.json data/results.json
```

Both runs use `SkillIndex.select` with the default renderer and BM25. The first allows ten entries with a nonbinding byte ceiling. The second allows 4,096 bytes without an entry limit.

| Policy | At least one label | All labels | All labels on multi-skill requests | Mean entries | Mean bytes | Over 4 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 10 | 3,777 / 4,392 | 2,744 / 4,392 | 1,073 / 2,249 | 10.0 | 3,778.50 | 1,126 |
| 4 KiB | 3,797 / 4,392 | 2,809 / 4,392 | 1,124 / 2,249 | 11.5 | 4,060.42 | 0 |

The full catalog takes 1,864,838 UTF-8 bytes in the default format, including separators. The overflow column counts selections strictly larger than 4,096 bytes, measured before any external truncation. Averages alone hide the 1,126 top-ten lists that crossed this threshold.

### Paired comparison

We matched the two selections by query ID. Both covered all labels on 2,732 queries. Only the byte budget covered all labels on 77 queries, only the top ten did so on 12, and both missed at least one label on 1,571. That gives a net gain of 65 fully covered queries, or 1.48 percentage points. The byte policy used more bytes and returned more records on average. The comparison changes the packing constraint and keeps the ranking method fixed.

### Limitations

Labels may omit interchangeable skills. There are no negative requests with zero relevant skills. No follow-up search, execution, embeddings, monetary cost or real-user success rate is measured. These are local results for this implementation. See [recorded counts](results.json).

### Semantic fallback check

Run `python -m benchmarks.skillret data --check-fallback` to repeat the 4 KiB comparison with an embedder that records calls. All 4,392 results were identical to the lexical run, including the selected IDs, context, counters and mode. Every query had a lexical candidate. There were zero embedding calls. This checks the fallback trigger and gives no evidence about the quality of vector ranking.

To exercise the semantic path with an installed local Ollama model, run `python -m examples.semantic`. The script uses the five German records in `examples/catalog.jsonl`, a 190-byte budget, a one-result limit and a minimum cosine similarity of 0.35. Each query runs through all four strategies. With local `embeddinggemma`, fallback found the calendar, slides and spreadsheet skills for the English requests. Neither BM25 nor fallback found the invoice or email skill. Both matched the literal PDF and Excel controls and returned no match for the unrelated volcano query. These eight hand-written checks are a smoke test. Results can vary by model revision and threshold.
