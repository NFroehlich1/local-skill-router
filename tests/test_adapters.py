import asyncio
import unittest

from skill_router import RouterError, SkillIndex


def row(key):
    return {"id": key, "name": key, "description": "Übertragen 📚"}


def render(item):
    return f"- {item['name']}: {item['description']}"


class AdapterTests(unittest.TestCase):
    def test_unicode_boundary(self):
        rows = [row("A1"), row("A2")]
        text = "\n".join(map(render, rows))
        index = SkillIndex(rows, render_item=render, measure=len, unit="characters")
        result = index.select(query="unrelated", budget=len(text))
        self.assertEqual((result["context"], result["unit"], result["used"]),
                         (text, "characters", len(text)))
        self.assertEqual(index.select(query="A1", budget=len(text)-1)["context"], render(rows[0]))
        default = SkillIndex(rows, render_item=render)
        self.assertEqual(default.select(query="A1", budget=1000)["used"], len(text.encode()))

    def test_custom_counter(self):
        idx = SkillIndex([row("test")], measure=lambda text: len(text.split()), unit="words",
                         render_item=render)
        self.assertEqual(idx.search(query="test", budget=4)["used"], 4)
        self.assertEqual(idx.search(query="test", budget=3)["mode"], "budget_too_small")

    def test_invalid_callbacks(self):
        for opts in (dict(unit="bytes"), dict(measure=len), dict(measure=len, unit="chars", count_tokens=len),
                     dict(render_item=lambda _: ""), dict(measure=lambda _: -1, unit="foo")):
            with self.assertRaises(RouterError):
                SkillIndex([row("test")], **opts)

    def test_provider_snapshot(self):
        rows = [row("alpha")]

        async def provider():
            return rows

        before = asyncio.run(SkillIndex.from_provider(provider))
        rows[0]["id"] = "beta"
        after = asyncio.run(SkillIndex.from_provider(provider))
        self.assertEqual(before.select(query="q", budget=300)["skills"][0]["id"], "alpha")
        self.assertEqual(after.select(query="q", budget=300)["skills"][0]["id"], "beta")
