"""Verify each README Python block both in checkout and wheel-only CI."""
import contextlib
import io
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReadmeTests(unittest.TestCase):
    def test_examples(self):
        md = (ROOT / "README.md").read_text(encoding="utf-8")
        blocks = re.findall(r"^\x60{3}python\n(.*?)^\x60{3}", md, re.S | re.M)
        self.assertGreaterEqual(len(blocks), 2)
        for i, code in enumerate(blocks):
            with self.subTest(block=i), contextlib.redirect_stdout(io.StringIO()) as out:
                exec(compile(code, "README.md", "exec"), {})
                if i == 0:
                    expected = re.search(r"^\x60{3}json\n(.*?)^\x60{3}", md, re.S | re.M)
                    self.assertEqual(json.loads(out.getvalue()), json.loads(expected.group(1)))


if __name__ == "__main__":
    unittest.main()
