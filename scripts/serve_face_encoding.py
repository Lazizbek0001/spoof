"""Serve the HTML test and forward its two requests to Face API.

Run: python scripts/serve_face_encoding.py
Open: http://127.0.0.1:8080

Uses only the Python standard library. No credentials or tokens are stored.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8080
API_BASE_URL = "https://api-face.wcoin.uz"
TIMEOUT_SECONDS = 20
HTML_FILE = Path(__file__).with_name("test_face_encoding.html")
MAX_REQUEST_BYTES = 16 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Do not log login requests, authorization headers or encodings.

    def reply(self, status, body, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.reply(status, json.dumps({"detail": message}).encode("utf-8"))

    def do_GET(self):
        if self.path in ("/", "/test_face_encoding.html"):
            self.reply(200, HTML_FILE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/me/face-encoding":
            self.forward()
        else:
            self.error(404, "Not found")

    def do_POST(self):
        if self.path == "/api/auth/login":
            self.forward()
        else:
            self.error(404, "Not found")

    def forward(self):
        # Only these fixed routes reach this method. No arbitrary proxy targets.
        origin = self.headers.get("Origin")
        allowed = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}
        if origin is not None and origin not in allowed:
            self.error(403, "Use the local test page")
            return
        headers = {"Accept": "application/json"}
        body = None
        if self.command == "POST":
            if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/x-www-form-urlencoded":
                self.error(415, "Expected form-encoded login")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_REQUEST_BYTES:
                self.error(413, "Login request is empty or too large")
                return
            body = self.rfile.read(size)
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        else:
            token = self.headers.get("Authorization", "")
            if not token.startswith("Bearer "):
                self.error(401, "Bearer token required")
                return
            headers["Authorization"] = token

        request = urllib.request.Request(
            API_BASE_URL + self.path, data=body, headers=headers, method=self.command
        )
        opener = urllib.request.build_opener(NoRedirect())
        try:
            try:
                upstream = opener.open(request, timeout=TIMEOUT_SECONDS)
            except urllib.error.HTTPError as exc:
                upstream = exc
            with upstream:
                payload = upstream.read(MAX_RESPONSE_BYTES + 1)
                if len(payload) > MAX_RESPONSE_BYTES:
                    self.error(502, "API response too large")
                    return
                self.reply(upstream.code, payload)
        except (urllib.error.URLError, TimeoutError, OSError):
            self.error(502, "Could not reach Face API")


def main():
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        print(f"Open http://{HOST}:{PORT}")
        print("Press Ctrl+C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
