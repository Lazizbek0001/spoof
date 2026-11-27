"""Local browser test: FACE API login + camera + remote spoof challenges.

Install: pip install fastapi uvicorn httpx "websockets>=14,<18"
Run:     python scripts/serve_spoof_web.py
Open:    http://127.0.0.1:8080
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware
from websockets.asyncio.client import connect

# ================= EDIT THESE VARIABLES =================
HOST = "127.0.0.1"
PORT = 8080
FACE_API_URL = "https://api-face.wcoin.uz"
SPOOF_WS_URL = "wss://spoof.wcoin.uz/ws/stream"
SPOOF_API_KEY = ""  # API_KEY from your remote spoof server's .env.
# =======================================================

HTML_FILE = Path(__file__).with_name("test_spoof_web.html")
MAX_LOGIN_BYTES = 16 * 1024
MAX_WS_BYTES = 2 * 1024 * 1024


def allowed_origins():
    return {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
        app.state.http = client
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.middleware("http")
async def local_only(request, call_next):
    origin = request.headers.get("origin")
    if origin is not None and origin not in allowed_origins():
        return JSONResponse({"detail": "Use the local test page"}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/")
async def index():
    return FileResponse(HTML_FILE, media_type="text/html")


@app.get("/config")
async def config():
    # The shared API key is deliberately never sent to the browser.
    return {"face_api_url": FACE_API_URL, "spoof_ws_url": SPOOF_WS_URL,
            "key_configured": bool(SPOOF_API_KEY.strip())}


async def forward(request, method, path, *, body=None, headers=None):
    try:
        upstream = await request.app.state.http.request(
            method, FACE_API_URL.rstrip("/") + path, content=body,
            headers={"Accept": "application/json", **(headers or {})},
        )
        return Response(upstream.content, status_code=upstream.status_code,
                        media_type="application/json")
    except httpx.RequestError:
        return JSONResponse({"detail": "Cannot reach FACE API"}, status_code=502)


@app.post("/api/auth/login")
async def login(request: Request):
    content_type = request.headers.get("content-type", "").split(";", 1)[0]
    if content_type != "application/x-www-form-urlencoded":
        return JSONResponse({"detail": "Expected form data"}, status_code=415)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_LOGIN_BYTES:
            return JSONResponse({"detail": "Login request too large"}, status_code=413)
    return await forward(request, "POST", "/api/auth/login", body=bytes(body),
                         headers={"Content-Type": content_type})


@app.get("/api/me/face-encoding")
async def encoding(request: Request):
    token = request.headers.get("authorization", "")
    if not token.startswith("Bearer "):
        return JSONResponse({"detail": "Bearer token required"}, status_code=401)
    return await forward(request, "GET", "/api/me/face-encoding",
                         headers={"Authorization": token})


async def relay(browser, upstream):
    async def to_upstream():
        while True:
            message = await browser.receive()
            if message["type"] == "websocket.disconnect":
                return
            payload = message.get("bytes")
            if payload is None:
                payload = message.get("text")
            if payload is not None:
                if len(payload) > MAX_WS_BYTES:
                    raise ValueError("WebSocket message too large")
                await upstream.send(payload)

    async def to_browser():
        async for message in upstream:
            if isinstance(message, bytes):
                await browser.send_bytes(message)
            else:
                await browser.send_text(message)

    tasks = [asyncio.create_task(to_upstream()), asyncio.create_task(to_browser())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@app.websocket("/ws/stream")
async def stream(browser: WebSocket):
    if browser.headers.get("origin") not in allowed_origins():
        await browser.close(code=1008)
        return
    await browser.accept()
    try:
        if not SPOOF_API_KEY.strip():
            await browser.send_json({
                "type": "proxy_error",
                "message": "Set SPOOF_API_KEY in serve_spoof_web.py, then restart it.",
            })
            return
        async with connect(
            SPOOF_WS_URL, additional_headers={"x-api-key": SPOOF_API_KEY},
            compression=None, open_timeout=10, close_timeout=2,
            max_size=MAX_WS_BYTES, max_queue=1,
        ) as upstream:
            await relay(browser, upstream)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        # Do not expose handshake headers, credentials or tokens in errors.
        try:
            await browser.send_json({
                "type": "proxy_error",
                "message": f"Spoof connection failed ({type(exc).__name__}). "
                           "Check SPOOF_WS_URL, API key, service logs and WebSocket proxy support.",
            })
        except Exception:
            pass
    finally:
        try:
            await browser.close()
        except Exception:
            pass


if __name__ == "__main__":
    print(f"Open http://{HOST}:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, access_log=False,
                ws_max_size=MAX_WS_BYTES, ws_max_queue=1)
