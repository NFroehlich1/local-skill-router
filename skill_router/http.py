# SPDX-License-Identifier: MIT
"""Small loopback transport for trusted local integrations, one scope per server."""
import hmac
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .core import RouterError, parse_json

MAX_BODY = 1024 * 1024


def make_server(index, token, port=8765):
    if not isinstance(token, str) or not re.fullmatch(r"[!-~]{24,512}", token):
        raise RouterError("Set SKILL_ROUTER_TOKEN to a random 24–512 character ASCII token")
    if type(port) is not int or not 0 <= port <= 65535:
        raise RouterError("Invalid port")
    bearer = ("Bearer " + token).encode("ascii")

    class Handler(BaseHTTPRequestHandler):
        server_version = "SkillRouter/0.4"
        sys_version = ""
        timeout = 10

        def log_message(self, *args):
            pass  # Keep queries, headers and request paths out of logs.

        def _send(self, status, data):
            payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            if status == 401:
                self.send_header("WWW-Authenticate", "Bearer")
            self.end_headers()
            self.wfile.write(payload)

        def _dispatch(self):
            auth = self.headers.get_all("Authorization") or []
            if len(auth) != 1 or not hmac.compare_digest(auth[0].encode("latin1"), bearer):
                raise RouterError("Bearer token required", "unauthorized", 401)
            if self.path not in ("/v1/select", "/v1/search"):
                raise RouterError("Unknown endpoint", "not_found", 404)
            if self.headers.get_content_type() != "application/json":
                raise RouterError("Expected application/json", "unsupported_media_type", 415)
            lengths = self.headers.get_all("Content-Length") or []
            if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                    or not re.fullmatch(r"[0-9]{1,12}", lengths[0])):
                raise RouterError("Expected a single Content-Length")
            length = int(lengths[0])
            if length > MAX_BODY:
                raise RouterError("Request exceeds 1 MiB", "too_large", 413)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise RouterError("Incomplete request")
            try:
                req = parse_json(raw.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise RouterError("Expected UTF-8") from exc
            return index.route(self.path.split("/")[-1], req)

        def do_POST(self):
            try:
                data = self._dispatch()
            except RouterError as exc:
                self._send(exc.status, exc.payload())
            except TimeoutError:
                self._send(408, RouterError("Request timeout", "timeout").payload())
            except Exception:
                self._send(500, RouterError("Internal server error", "internal").payload())
            else:
                self._send(200, data)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
