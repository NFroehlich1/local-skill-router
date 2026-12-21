# SPDX-License-Identifier: MIT
import argparse
import json
import os
import sys

from .core import RouterError, SkillIndex, parse_json, read_catalog
from .http import make_server


def token_counter(encoding):
    if not encoding:
        return None
    try:
        import tiktoken
    except ImportError as exc:
        raise RouterError("Install the tokens extra to use --encoding", "configuration") from exc
    try:
        codec = tiktoken.get_encoding(encoding)
    except Exception as exc:
        raise RouterError("Cannot load tokenizer vocabulary", "configuration") from exc
    return lambda text: len(codec.encode_ordinary(text))


def main():
    parser = argparse.ArgumentParser(description="Read a JSONL skill catalog; select/search read a JSON request from stdin.")
    parser.add_argument("action", choices=("select", "search", "serve"))
    parser.add_argument("catalog", help="Path to an authorized JSONL catalog")
    parser.add_argument("--port", type=int, default=8765, help="Loopback port for serve (default 8765)")
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--min-coverage", type=float, default=0.5,
                        help="Term coverage needed to skip semantic search in adaptive mode")
    parser.add_argument("--cache", help="SQLite document cache path (requires --embeddinggemma)")
    parser.add_argument("--cache-scope", help="Stable authorization scope for the cache")
    parser.add_argument("--cache-model", help="Model revision and embedding format for the cache")
    parser.add_argument("--encoding", choices=("o200k_base", "cl100k_base"),
                        help="Count tokens with tiktoken instead of UTF-8 bytes")
    parser.add_argument("--embeddinggemma", action="store_true",
                        help="Use local Ollama EmbeddingGemma when BM25 has no matches")
    args = parser.parse_args()
    try:
        embedder = None
        if args.embeddinggemma:
            from .ollama import EmbeddingGemma
            embedder = EmbeddingGemma()
        if any(v is not None for v in (args.cache, args.cache_scope, args.cache_model)):
            if not (embedder and args.cache and args.cache_scope and args.cache_model):
                raise RouterError("Cache requires --embeddinggemma, --cache, --cache-scope and --cache-model")
            from .cache import CachedEmbedder
            embedder = CachedEmbedder(embedder, args.cache, scope=args.cache_scope, model=args.cache_model)
        index = SkillIndex(read_catalog(args.catalog), min_similarity=args.min_similarity,
                           count_tokens=token_counter(args.encoding), embedder=embedder,
                           min_coverage=args.min_coverage)
        if args.action == "serve":
            with make_server(index, os.getenv("SKILL_ROUTER_TOKEN"), args.port) as server:
                print(f"Listening on http://127.0.0.1:{server.server_port}/v1", file=sys.stderr, flush=True)
                server.serve_forever()
        else:
            result = index.route(args.action, parse_json(sys.stdin.buffer.read().decode("utf-8")))
            print(json.dumps(result, ensure_ascii=False))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as exc:
        error = exc if isinstance(exc, RouterError) else RouterError(str(exc), "configuration")
        print(json.dumps(error.payload()), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
