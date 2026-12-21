import http.client
import json
import os
import secrets
import shutil
import subprocess
import threading
import unittest
from pathlib import Path

from skill_router import RouterError, SkillIndex, read_catalog
from skill_router.http import make_server

ROOT = Path(__file__).resolve().parents[1]


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = secrets.token_urlsafe(32)
        cls.idx = SkillIndex(read_catalog(ROOT / "examples" / "catalog.jsonl"))
        cls.server = make_server(cls.idx, cls.token, port=0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def post(self, path, body, *, auth=True, content_type="application/json"):
        client = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            headers = {"Content-Type": content_type}
            if auth:
                headers["Authorization"] = "Bearer " + self.token
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            client.request("POST", path, body, headers)
            response = client.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return response.status, json.loads(response.read())
        finally:
            client.close()

    def test_local_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        with self.assertRaises(RouterError):
            make_server(self.idx, "", 0)

    def test_auth(self):
        self.assertEqual(self.post("/v1/search", {}, auth=False)[0], 401)

    def test_parity(self):
        req = {"query": "PDF prüfen", "budget": 1000}
        for action in ("select", "search"):
            self.assertEqual(self.post("/v1/" + action, req), (200, self.idx.route(action, req)))

    def test_errors(self):
        self.assertEqual(self.post("/v1/load", {})[0], 404)
        self.assertEqual(self.post("/v1/search", b"\xff")[0], 400)
        self.assertEqual(self.post("/v1/search", {}, content_type="text/plain")[0], 415)
        self.assertEqual(self.post("/v1/select", {"query": "x", "required_ids": ["files:pdf"],
                                                  "budget": 10})[0], 422)

    @unittest.skipUnless(shutil.which("node"), "Optional Node runtime unavailable")
    def test_js_client(self):
        proc = subprocess.run(["node", "examples/client.mjs"], cwd=ROOT, text=True, timeout=12,
                              capture_output=True, check=True, env=dict(os.environ,
                              SKILL_ROUTER_TOKEN=self.token, SKILL_ROUTER_PORT=str(self.server.server_port)))
        out = json.loads(proc.stdout)
        self.assertEqual([s["id"] for s in out["first"]["skills"]], ["files:pdf", "files:sheet"])
        self.assertEqual([s["id"] for s in out["next"]["skills"]], ["office:slides"])

    def test_vector_ranking_over_http(self):
        from unittest.mock import Mock
        provider = Mock()
        provider.embed_documents.return_value = [[1, 0], [0, 1]]
        provider.embed_query.return_value = [0, 1]
        index = SkillIndex(list(read_catalog(ROOT / "examples" / "catalog.jsonl"))[:2], embedder=provider)
        with make_server(index, self.token, port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.server = server
            try:
                request = {"query": "spreadsheet", "budget": 200, "ranking": "semantic"}
                self.assertEqual(self.post("/v1/search", request, auth=False)[0], 401)
                provider.embed_documents.assert_not_called()
                status, result = self.post("/v1/search", request)
                self.assertEqual((status, result["mode"], result["skills"][0]["id"]),
                                 (200, "semantic", "files:sheet"))
                weak = dict(request, query="PDF invoice totals", ranking="adaptive")
                status, result = self.post("/v1/search", weak)
                self.assertEqual((status, result["mode"]), (200, "hybrid"))
                provider.embed_query.side_effect = TimeoutError("private")
                status, error = self.post("/v1/select", request)
                self.assertEqual((status, error["error"]["code"]), (503, "embedding_error"))
                self.assertNotIn("private", str(error))
            finally:
                server.shutdown()
                thread.join(timeout=3)
