"""Manual cross-language smoke test. Requires local Ollama with embeddinggemma."""
from pathlib import Path

from skill_router import SkillIndex, read_catalog
from skill_router.ollama import EmbeddingGemma

CASES = [
    ("Schedule a meeting", "calendar:find"),
    ("Extract invoice totals", "files:pdf"),
    ("Create a slide deck", "office:slides"),
    ("Send a message", "mail:draft"),
    ("Edit a spreadsheet", "files:sheet"),
    ("PDF", "files:pdf"),
    ("Excel", "files:sheet"),
    ("unrelated volcano", None),
]


if __name__ == "__main__":
    catalog = read_catalog(Path(__file__).with_name("catalog.jsonl"))
    index = SkillIndex(catalog, embedder=EmbeddingGemma())
    for query, expected in CASES:
        print(query, "expected", expected)
        for strategy in ("bm25", "fallback", "semantic", "hybrid"):
            result = index.search(query=query, budget=190, limit=1, ranking=strategy)
            actual = next((item["id"] for item in result["skills"]), None)
            print("  ", strategy, result["mode"], actual, "OK" if actual == expected else "MISS")
