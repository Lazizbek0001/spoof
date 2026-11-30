from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import asyncio
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from face_util.anti_spoof_infer import infer_antispoof_batch
from face_util.gpu_utils import describe_runtime, get_runtime_info
from src.batching import MicroBatcher
from src.config import settings
from src.executors import BoundedExecutor, CapacityError
from src.face_actions import FaceActionAnalyzer
from src.helpers import check_api_key, decode_frame, run_in_pool, warmup_antispoof, warmup_cpu_thread
from src.recognition import FaceRecognizer
from src.session import MAX_REFERENCE_VECTORS, Session

LANDMARKER_MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker.task"


# ---------------------------------------------------------------- lifespan

@asynccontextmanager
async def lifespan(app: FastAPI):
    cv2.setNumThreads(1)  # parallelism comes from the pools, not OpenCV

    cpu_pool = BoundedExecutor(settings.cpu_workers, thread_name_prefix="cpu")
    gpu_pool = BoundedExecutor(1, thread_name_prefix="gpu")
    recog_pool = BoundedExecutor(settings.recog_workers, thread_name_prefix="recog")
    state = app.state
    state.cpu_pool = cpu_pool
    state.recog_pool = recog_pool
    state.batcher = None
    state.face_analyzer = None
    try:
        state.batcher = MicroBatcher(
            infer_antispoof_batch, gpu_pool,
            max_batch=settings.max_batch, max_wait=settings.max_batch_wait_ms / 1000,
            max_queue=settings.max_sessions,
        )
        state.face_analyzer = FaceActionAnalyzer(model_path=LANDMARKER_MODEL)
        state.recognizer = FaceRecognizer()
        state.active_sessions = 0
        state.active_embeddings = 0

        print("[startup]\n" + describe_runtime())
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(gpu_pool, warmup_antispoof)
        await asyncio.gather(*(
            loop.run_in_executor(cpu_pool, warmup_cpu_thread, state.face_analyzer)
            for _ in range(settings.cpu_workers)
        ))
        await loop.run_in_executor(recog_pool, state.recognizer.warmup)
        state.batcher.start()
        print(f"[startup] ready cpu_workers={settings.cpu_workers} max_batch={settings.max_batch}")
        yield
    finally:
        if state.batcher is not None:
            await state.batcher.stop()
        # Drain native calls before destroying resources used by those calls.
        for pool in (cpu_pool, gpu_pool, recog_pool):
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
        if state.face_analyzer is not None:
            state.face_analyzer.close()


app = FastAPI(title="Liveness API", lifespan=lifespan)


# ---------------------------------------------------------------- websocket

@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    if not await check_api_key(websocket, settings.api_key):
        return
    state = websocket.app.state
    if state.active_sessions >= settings.max_sessions:
        await websocket.close(code=1013, reason="Server busy")
        return

    state.active_sessions += 1
    session = None
    try:
        await websocket.accept()
        session = Session(websocket)
        await session.run()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        if session:
            try:
                await session.fail(session.stage, "server_error", error=str(exc))
            except Exception:
                pass
    finally:
        state.active_sessions -= 1
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------- enrollment

class EmbedRequest(BaseModel):
    image: str = Field(max_length=settings.max_frame_bytes * 4 // 3 + 1024)


@app.post("/embed")
async def embed(body: EmbedRequest, x_api_key: str = Header(default="")):
    """
    Turn an enrollment photo into the reference vector the client later sends
    over the websocket. Uses the same model as the stream, so vectors match.
    """
    if x_api_key != settings.api_key:
        raise HTTPException(401, "Invalid API key")

    state = app.state
    if state.active_embeddings >= settings.recog_workers * 2:
        raise HTTPException(429, "Enrollment capacity reached")
    state.active_embeddings += 1
    try:
        frame = await run_in_pool(state.cpu_pool, decode_frame, body.image, timeout=10)
        if frame is None:
            raise HTTPException(400, "cannot_decode_image")
        try:
            vector = await run_in_pool(state.recog_pool, state.recognizer.embed, frame, timeout=30)
        except ValueError:
            raise HTTPException(422, "exactly_one_face_required")
        return {"model": state.recognizer.MODEL, "dim": state.recognizer.DIM,
                "embedding": vector.tolist()}
    except CapacityError:
        raise HTTPException(503, "Inference capacity reached")
    except asyncio.TimeoutError:
        raise HTTPException(504, "Inference timed out")
    finally:
        state.active_embeddings -= 1



# Several enrollment photos of one person, returned as a ready-to-send reference.
MAX_VECTOR_IMAGES = MAX_REFERENCE_VECTORS
# Largest cosine distance allowed between any two photos in one request.
# Stops photos of different people from ending up in one reference set,
# where any one of them would pass. Uncalibrated, like the match threshold.
VECTOR_MAX_PAIR_DISTANCE = float(os.getenv("VECTOR_MAX_PAIR_DISTANCE", "0.60"))


async def _vector_for_upload(state, upload: UploadFile) -> dict:
    data = await upload.read(settings.max_frame_bytes + 1)
    if not data:
        return {"ok": False, "error": "empty_file"}
    if len(data) > settings.max_frame_bytes:
        return {"ok": False, "error": "file_too_large"}
    frame = await run_in_pool(state.cpu_pool, decode_frame, data, timeout=10)
    if frame is None:
        return {"ok": False, "error": "cannot_decode_image"}
    try:
        face = await run_in_pool(state.recog_pool, state.recognizer.describe, frame, timeout=30)
    except ValueError as exc:
        return {"ok": False, "error": str(exc) or "face_not_usable"}
    return {"ok": True, "det_score": face["det_score"], "bbox": face["bbox"],
            "image_size": [int(frame.shape[1]), int(frame.shape[0])],
            "embedding": face["embedding"]}


@app.post("/vectors")
async def create_vectors(request: Request, x_api_key: str = Header(default="")):
    """
    multipart/form-data with 1..10 image files (field name "images").
    Returns one 512-value buffalo_l vector per usable photo, plus a
    "reference" message that can be sent over /ws/stream unchanged.
    """
    if not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
        raise HTTPException(401, "Invalid API key")

    # Reject oversized bodies before any parsing when the client declares a size.
    limit = MAX_VECTOR_IMAGES * (settings.max_frame_bytes + 64 * 1024)
    try:
        declared = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise HTTPException(400, "invalid_content_length")
    if declared > limit:
        raise HTTPException(413, "request_too_large")

    state = app.state
    if state.active_embeddings >= settings.recog_workers * 2:
        raise HTTPException(429, "Enrollment capacity reached")
    state.active_embeddings += 1
    try:
        async with request.form(max_files=MAX_VECTOR_IMAGES,
                                max_fields=MAX_VECTOR_IMAGES) as form:
            uploads = [v for _, v in form.multi_items() if not isinstance(v, str)]
            if not uploads:
                raise HTTPException(400, "no_images")
            results = []
            for index, upload in enumerate(uploads):
                result = await _vector_for_upload(state, upload)
                results.append({"index": index, "filename": upload.filename, **result})
    except CapacityError:
        raise HTTPException(503, "Inference capacity reached")
    except asyncio.TimeoutError:
        raise HTTPException(504, "Inference timed out")
    finally:
        state.active_embeddings -= 1

    embeddings = []
    for r in results:
        if r["ok"]:
            r["embedding_index"] = len(embeddings)
            embeddings.append(r.pop("embedding"))
    if not embeddings:
        raise HTTPException(422, {"error": "no_usable_face", "results": results})

    rows = np.stack(embeddings)
    max_distance = 0.0
    if len(rows) > 1:
        max_distance = float(1.0 - np.clip((rows @ rows.T).min(), -1.0, 1.0))
    if max_distance > VECTOR_MAX_PAIR_DISTANCE:
        raise HTTPException(422, {"error": "faces_do_not_match", "max_pair_distance":
                                  round(max_distance, 4), "limit": VECTOR_MAX_PAIR_DISTANCE,
                                  "results": results})

    vectors = [row.tolist() for row in rows]
    return {
        "model": state.recognizer.MODEL,
        "dim": state.recognizer.DIM,
        "count": len(vectors),
        "failed": len(results) - len(vectors),
        "max_pair_distance": round(max_distance, 4),
        "results": results,
        "reference": {"type": "reference", "model_name": state.recognizer.MODEL,
                      "embeddings": vectors},
    }


@app.get("/health")
async def health():
    return {
        "ok": True,
        "runtime": get_runtime_info(),
        "active_sessions": app.state.active_sessions,
        "max_sessions": settings.max_sessions,
        "challenge": {
            "default": settings.challenge_default,
            "client_choice": settings.challenge_client_choice,
            "steps": settings.challenge_steps,
        },
        "antispoof_batching": app.state.batcher.stats(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
