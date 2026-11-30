"""Local test page for this project: your encoding + camera -> your spoof server.

No logins and no FACE API. A browser WebSocket cannot send the x-api-key
header, so this small relay adds it, reading API_KEY from the project's .env.

1. Start the spoof server:   python main.py
2. Start this page:          python local_test/serve.py
3. Open:                     http://127.0.0.1:8090

Optional environment variables:
  SPOOF_WS_URL   default ws://127.0.0.1:8000/ws/stream
  TEST_PORT      default 8090
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from websockets.asyncio.client import connect

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")

API_KEY = os.getenv("API_KEY", "").strip()
SPOOF_WS_URL = os.getenv("SPOOF_WS_URL", "ws://127.0.0.1:8000/ws/stream")
PORT = int(os.getenv("TEST_PORT", "8090"))
REFERENCE_FILE = HERE / "reference.json"   # git-ignored: your personal encoding
MAX_WS_BYTES = 4 * 1024 * 1024

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def local_origin(origin: str | None) -> bool:
    return origin in {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}


@app.middleware("http")
async def no_store(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
async def index():
    return FileResponse(HERE / "index.html", media_type="text/html")


@app.get("/reference")
async def reference():
    """The saved encoding, so the page starts pre-filled. 404 if none is saved."""
    if not REFERENCE_FILE.is_file():
        return JSONResponse({"detail": "No local_test/reference.json"}, status_code=404)
    return JSONResponse(json.loads(REFERENCE_FILE.read_text()))


@app.get("/config")
async def config():
    return {"spoof_ws_url": SPOOF_WS_URL, "key_configured": bool(API_KEY),
            "reference_saved": REFERENCE_FILE.is_file()}


@app.websocket("/ws")
async def relay(browser: WebSocket):
    if not local_origin(browser.headers.get("origin")):
        await browser.close(code=1008)
        return
    await browser.accept()
    if not API_KEY:
        await browser.send_json({"type": "proxy_error", "message": "API_KEY is missing from .env"})
        await browser.close()
        return
    try:
        async with connect(SPOOF_WS_URL, additional_headers={"x-api-key": API_KEY},
                           max_size=MAX_WS_BYTES, max_queue=1, open_timeout=5) as server:
            async def to_server():
                while True:
                    message = await browser.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    payload = message.get("bytes")
                    if payload is None:
                        payload = message.get("text")
                    if payload is not None:
                        await server.send(payload)

            async def to_browser():
                async for message in server:
                    if isinstance(message, bytes):
                        await browser.send_bytes(message)
                    else:
                        await browser.send_text(message)

            tasks = [asyncio.create_task(to_server()), asyncio.create_task(to_browser())]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await browser.send_json({
                "type": "proxy_error",
                "message": f"Cannot reach the spoof server at {SPOOF_WS_URL} ({type(exc).__name__}). "
                           "Is `python main.py` running?",
            })
        except Exception:
            pass
    finally:
        try:
            await browser.close()
        except Exception:
            pass


if __name__ == "__main__":
    print(f"Spoof server: {SPOOF_WS_URL}")
    print(f"Open http://127.0.0.1:{PORT}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning",
                ws_max_size=MAX_WS_BYTES)
