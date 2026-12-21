# Adaptive retrieval and local embedding costs

## What changed when the first lexical match was weak?

On a small four-language fixture, adaptive retrieval covered **56 of 60** requests with at least one target. The previous fallback covered **52 of 60**. All four gains involved a lexical hit. The adaptive policy kept complete coverage on every request the fallback already covered. It embedded 19 more queries per pass. Always using hybrid retrieval matched adaptive coverage and placed one additional single target first.

| Strategy | First result correct, single target | All targets in first three | Both targets in first three | Queries embedded / 72 | Median, ms | p95, ms | Peak Python KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 12/48 | 25/60 | 6/12 | 0 | 0.053 | 0.102 | 65 |
| Fallback | 36/48 | 52/60 | 9/12 | 42 | 13.86 | 25.09 | 837 |
| Adaptive | 42/48 | 56/60 | 12/12 | 61 | 16.80 | 26.91 | 837 |
| Semantic | 43/48 | 55/60 | 12/12 | 72 | 17.77 | 27.25 | 837 |
| Hybrid | 43/48 | 56/60 | 12/12 | 72 | 17.72 | 26.92 | 837 |

All five strategies returned no results on the 12 unrelated queries. These are simple negative controls. They do not establish a production false-positive rate.

| Complete coverage within three results | English | German | Spanish | French |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 13/15 | 4/15 | 4/15 | 4/15 |
| Fallback | 13/15 | 13/15 | 13/15 | 13/15 |
| Adaptive | 14/15 | 14/15 | 14/15 | 14/15 |
| Semantic | 13/15 | 14/15 | 14/15 | 14/15 |
| Hybrid | 14/15 | 14/15 | 14/15 | 14/15 |

Cases 36, 57, 58 and 59 account for the four gains. In case 36, “Make this picture narrower” matched “Make a snapshot” in the database backup skill. Adaptive ranking brought the photo resizer to first place. The other three gains are translations of one request to back up a database and run Python tests. They are correlated observations. The fixture contains 18 hand-written intents in four languages, including 12 single-target intents, three two-target intents and three unrelated intents, against 16 English skills. This is a diagnostic dataset, with no held-out production sample. The labels, 512-byte budget and three-entry limit apply to this fixture alone.

## Persistence and scaling

With the model warm, we started six fresh Python processes in three pairs. Each pair used its own SQLite file and the same semantic query. The median time from index construction to the first returned result was **253.34 ms** with an empty cache and **13.50 ms** after reopening it. The second process regenerated zero document vectors. Both processes embedded the query once and returned identical IDs. Startup of the interpreter is excluded. The database occupied 140 KiB.

We separately measured client costs on the first 100 and 1,000 [pinned SkillRet](README.md) records with descriptions up to 1,024 characters. The queries here are workload inputs only. The English fixture labels do not apply to these catalogs.

| Skills | First semantic lookup, empty cache | Adaptive median / p95 | Hybrid median / p95 | BM25 median / p95 | SQLite file |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 1.12 s | 20.05 / 30.14 ms | 20.94 / 34.50 ms | 0.008 / 0.025 ms | 0.79 MiB |
| 1,000 | 9.06 s | 36.51 / 49.91 ms | 36.82 / 50.43 ms | 0.007 / 0.033 ms | 7.88 MiB |

| Skills | BM25 retained / peak | Semantic retained / peak |
| ---: | ---: | ---: |
| 100 | 0.59 / 0.75 MiB | 2.95 / 5.30 MiB |
| 1,000 | 3.80 / 5.47 MiB | 27.30 / 50.79 MiB |

## Method and reproduction

Measurements used Python 3.13.18 on macOS arm64 with local Ollama EmbeddingGemma. The full model digest is recorded in the [multilingual results](multilingual-results.json) and [scale results](scale-results.json). We used cosine cutoff 0.35 and minimum lexical coverage 0.5. Ranking uses whole metadata entries. Each mode used the same [fixture](multilingual.json).

- Timings use the wall clock around synchronous search. We warmed the model and built the document vectors before timing. The language comparison mixed the five strategies in seeded random order for three passes, giving 216 observations per strategy. Each pass had to reproduce the same IDs and modes. Repetitions affect latency statistics only. The scale run used one pass of 72 queries per mode and size, and one empty-cache build per size. The p95 is the nearest-rank percentile.
- Memory uses Python's tracemalloc in separate, untimed passes starting before index construction, after loading the source data. The small fixture records peak allocations over a fresh in-memory index and one pass. The scale run records current and peak allocations after one lookup on a fresh index with an already populated SQLite file. These numbers exclude Ollama, most native allocations and the operating system's file cache. They are not total machine memory.
- These measurements cover metadata retrieval. They exclude agent execution, language model output, downstream token cost and concurrency under production load. Latency depends on hardware and other work on the host.

From the repository root, use a running local Ollama instance with embeddinggemma installed. Supply a model label matching your local revision. The label documents the run, while the adapter always requests the local embeddinggemma model. Download the pinned data using the [lexical benchmark instructions](README.md) before running the scale test.

```sh
python -m benchmarks.multilingual --model embeddinggemma-local-v1 --output results-local.json
python -m benchmarks.scale data --model embeddinggemma-local-v1 > scale-local.json
```
