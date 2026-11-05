import asyncio
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import httpx
    import fastapi
    import uvicorn
    from websockets.asyncio.client import connect
    HAS_WEB_DEPS = True
except ImportError:
    HAS_WEB_DEPS = False


if HAS_WEB_DEPS:
    source = Path(__file__).parents[1] / "scripts/serve_spoof_web.py"
    spec = importlib.util.spec_from_file_location("_web_gateway_test_target", source)
    gateway = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gateway
    spec.loader.exec_module(gateway)


class Browser:
    def __init__(self):
        self.headers = {"origin": "http://127.0.0.1:8080"}
        self.incoming = asyncio.Queue()
        self.outgoing = []
        self.accepted = False
        self.close_code = None
        self.reader_cancelled = False

    async def accept(self):
        self.accepted = True

    async def receive(self):
        try:
            return await self.incoming.get()
        except asyncio.CancelledError:
            self.reader_cancelled = True
            raise

    async def send_text(self, data):
        self.outgoing.append(data)

    async def send_bytes(self, data):
        self.outgoing.append(data)

    async def send_json(self, data):
        self.outgoing.append(json.dumps(data))

    async def close(self, code=1000):
        self.close_code = code


class Upstream:
    def __init__(self):
        self.sent = []
        self.two_messages = asyncio.Event()

    async def send(self, payload):
        self.sent.append(payload)
        if len(self.sent) == 2:
            self.two_messages.set()

    async def __aiter__(self):
        await self.two_messages.wait()
        yield json.dumps({"type": "reference_ok"})
        yield json.dumps({"type": "final", "ok": False, "reason": "face_not_matched"})


@unittest.skipUnless(HAS_WEB_DEPS, "Install requirements-web-test.txt for gateway tests")
class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []

        def handle(request):
            self.requests.append(request)
            if request.url.path == "/api/auth/login":
                return httpx.Response(200, json={"access_token": "test-token", "token_type": "bearer"})
            return httpx.Response(200, json={"face_id": 1, "profile_id": 26,
                                            "model_name": "buffalo_l", "embedding": [0.1] * 512})

        self.upstream_http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        gateway.app.state.http = self.upstream_http
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app),
                                        base_url="http://127.0.0.1:8080")

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.upstream_http.aclose()

    async def test_page_has_camera_and_config_never_returns_key(self):
        page = await self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("getUserMedia", page.text)
        self.assertIn("/ws/stream", page.text)
        with patch.object(gateway, "SPOOF_API_KEY", "test-only-secret"):
            response = await self.client.get("/config")
        self.assertTrue(response.json()["key_configured"])
        self.assertNotIn("test-only-secret", response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")

    async def test_exact_login_and_bearer_forwarding(self):
        response = await self.client.post("/api/auth/login", data={
            "grant_type": "password", "username": "test-user", "password": "test-password",
        })
        self.assertEqual(response.json()["access_token"], "test-token")
        request = self.requests[-1]
        self.assertEqual(str(request.url), "https://api-face.wcoin.uz/api/auth/login")
        self.assertIn(b"username=test-user", request.content)
        self.assertEqual(request.headers["content-type"], "application/x-www-form-urlencoded")
        response = await self.client.get("/api/me/face-encoding", headers={"Authorization": "Bearer test-token"})
        self.assertEqual(response.json()["model_name"], "buffalo_l")
        self.assertEqual(self.requests[-1].headers["authorization"], "Bearer test-token")

    async def test_missing_token_rejected_before_upstream(self):
        response = await self.client.get("/api/me/face-encoding")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.requests, [])

    async def test_remote_origin_and_host_rejected(self):
        response = await self.client.post("/api/auth/login", data={"username": "x"},
                                          headers={"Origin": "https://example.com"})
        self.assertEqual(response.status_code, 403)
        response = await self.client.get("/config", headers={"Host": "example.com"})
        self.assertEqual(response.status_code, 400)

    async def test_wrong_or_oversized_login_body_rejected(self):
        response = await self.client.post("/api/auth/login", json={"username": "x"})
        self.assertEqual(response.status_code, 415)
        response = await self.client.post("/api/auth/login", content=b"x" * 20000,
                                          headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.requests, [])

    async def test_relay_preserves_binary_reference_and_final(self):
        browser, upstream = Browser(), Upstream()
        reference = json.dumps({"type": "reference", "model_name": "buffalo_l", "embedding": [0.1] * 512})
        await browser.incoming.put({"type": "websocket.receive", "text": reference})
        await browser.incoming.put({"type": "websocket.receive", "bytes": b"jpeg"})
        await asyncio.wait_for(gateway.relay(browser, upstream), timeout=1)
        self.assertEqual(upstream.sent, [reference, b"jpeg"])
        self.assertEqual(json.loads(browser.outgoing[-1])["reason"], "face_not_matched")
        self.assertTrue(browser.reader_cancelled)

    async def test_socket_reports_missing_key_without_connecting(self):
        browser = Browser()
        with patch.object(gateway, "SPOOF_API_KEY", ""), patch.object(gateway, "connect") as connect:
            await gateway.stream(browser)
        connect.assert_not_called()
        self.assertEqual(json.loads(browser.outgoing[-1])["type"], "proxy_error")

    async def test_socket_rejects_remote_origin_before_accept(self):
        browser = Browser()
        browser.headers["origin"] = "https://example.com"
        await gateway.stream(browser)
        self.assertFalse(browser.accepted)
        self.assertEqual(browser.close_code, 1008)

    async def test_socket_adds_api_key_only_on_upstream_connection(self):
        browser, upstream = Browser(), Upstream()
        await browser.incoming.put({"type": "websocket.receive", "text": "reference"})
        await browser.incoming.put({"type": "websocket.receive", "bytes": b"jpeg"})

        class Connection:
            async def __aenter__(self):
                return upstream

            async def __aexit__(self, *args):
                pass

        with patch.object(gateway, "SPOOF_API_KEY", "test-only-secret"), \
             patch.object(gateway, "connect", return_value=Connection()) as connect:
            await asyncio.wait_for(gateway.stream(browser), timeout=1)
        self.assertEqual(connect.call_args.kwargs["additional_headers"], {"x-api-key": "test-only-secret"})
        self.assertNotIn("test-only-secret", str(browser.outgoing))
