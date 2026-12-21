import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from skill_router import SkillIndex, read_catalog

ROOT = Path(__file__).resolve().parents[1]


class OptionalTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("yaml"), "Optional PyYAML unavailable")
    def test_import(self):
        from examples.import_skills import catalog
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "billing" / "pdf"
            folder.mkdir(parents=True)
            path = folder / "SKILL.md"
            path.write_text("---\nname: reader\ndescription: >-\n  Read\n  PDF\n---\nPrivate body",
                            encoding="utf-8")
            self.assertEqual(catalog(td), [{"id": "billing/pdf", "name": "reader", "description": "Read PDF"}])
            path.write_text("No metadata", encoding="utf-8")
            with self.assertRaises(ValueError):
                catalog(td)

    @unittest.skipUnless(importlib.util.find_spec("jsonschema"), "Optional jsonschema unavailable")
    def test_openapi_examples(self):
        import jsonschema
        spec = json.loads((ROOT / "openapi.json").read_text(encoding="utf-8"))
        index = SkillIndex(read_catalog(ROOT / "examples" / "catalog.jsonl"))
        for endpoint, desc in spec["paths"].items():
            example = desc["post"]["requestBody"]["content"]["application/json"]["example"]
            result = index.route(endpoint.split("/")[-1], example)
            for data, kind in [(example, "Request"), (result, "Result")]:
                jsonschema.Draft202012Validator({"components": spec["components"],
                       "$ref": "#/components/schemas/" + kind}).validate(data)
