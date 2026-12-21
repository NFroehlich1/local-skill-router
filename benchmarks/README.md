# Reproducing the lexical retrieval benchmark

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
