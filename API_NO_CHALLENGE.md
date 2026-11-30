# Calling the API without the challenge

This guide covers the "no challenge" mode. In this mode the user does not turn
their head, blink or smile. The server only checks two things on the camera
frames:

1. **Liveness (anti-spoof):** the face is real, not a photo or a screen.
2. **Identity:** the face matches the reference embedding you send.

The session ends as soon as both pass. This usually takes 1–3 seconds of video.

With the challenge skipped, the server uses the **eased** policy: a shorter
evidence window and softer thresholds (see [Thresholds](#thresholds)).

Endpoints used:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check whether the challenge can be turned off |
| `POST /vectors` | **New:** create face vectors from 1–10 enrollment photos |
| `POST /embed` | Create one face vector from a base64 photo (older) |
| `WS /ws/stream` | Live verification from camera frames |

---

## Overview

```
client                                   server  (wss://<host>/ws/stream)
  |  connect, header x-api-key: <API_KEY>   |
  |---------------------------------------->|
  |  {"type":"options","challenge":false}   |
  |---------------------------------------->|
  |        {"type":"options_ok",...}        |
  |<----------------------------------------|
  | {"type":"reference","embeddings":[..]} |
  |---------------------------------------->|
  |       {"type":"reference_ok",...}       |
  |<----------------------------------------|
  |  frame (JPEG), ~8 per second            |
  |---------------------------------------->|
  |        {"type":"ack",...}  per frame    |
  |<----------------------------------------|
  |              ... repeat ...             |
  |  {"type":"final","ok":true|false,...}   |
  |<----------------------------------------|
```

---

## 1. Check the server allows it

```bash
curl https://<host>/health
```

```json
"challenge": { "default": true, "client_choice": true, "steps": 1 }
```

- `client_choice: true`: a client can turn the challenge off. This is required.
- `client_choice: false`: the server is locked. Sending `"challenge": false`
  returns `{"type":"error","message":"challenge_option_locked"}`.
- `default: false`: every connection already starts without the challenge,
  so step 3 below is optional.

Both values come from the server's `.env`: `CHALLENGE_DEFAULT` and
`CHALLENGE_CLIENT_CHOICE` (both default to `true`).

---

## 2. Get the reference embedding

The server compares the camera face against one or more **512-value
buffalo_l vectors** that you supply. There are three ways to get them:

| Source | Use when |
|---|---|
| **`POST /vectors`** (recommended) | You have 1–10 enrollment photos as files |
| `POST /embed` | You have one photo as base64 in JSON (older endpoint, still supported) |
| The FACE API | The user is already enrolled there (`model_name` must be `buffalo_l`) |

All three use the same model, so their vectors are interchangeable.

### 2a. `POST /vectors`: create face vectors from photos

Upload the photos as `multipart/form-data`, using one `images` field per file.

```bash
curl -X POST https://<host>/vectors \
  -H "x-api-key: $API_KEY" \
  -F "images=@front.jpg" \
  -F "images=@front_glasses.jpg" \
  -F "images=@front_daylight.jpg"
```

**Request rules**

| Rule | Value |
|---|---|
| Auth | `x-api-key` header, same key as the WebSocket |
| Files per request | 1–10 (the most a `reference` message accepts) |
| Each file | JPEG or PNG, ≤ 2 MB, ≤ 4 megapixels |
| Each photo | exactly **one** face, front-facing, well lit, eyes open |

Using several photos of the same person (for example with and without
glasses, or in different lighting) makes matching more reliable: during
verification, the closest vector decides.

**Response `200`**

```json
{
  "model": "buffalo_l",
  "dim": 512,
  "count": 2,
  "failed": 1,
  "max_pair_distance": 0.2413,
  "results": [
    { "index": 0, "filename": "front.jpg", "ok": true, "embedding_index": 0,
      "det_score": 0.8731, "bbox": [212.4, 140.9, 418.2, 402.7], "image_size": [640, 480] },
    { "index": 1, "filename": "front_glasses.jpg", "ok": false,
      "error": "exactly_one_face_required" },
    { "index": 2, "filename": "front_daylight.jpg", "ok": true, "embedding_index": 1,
      "det_score": 0.8512, "bbox": [198.0, 133.5, 401.6, 391.2], "image_size": [640, 480] }
  ],
  "reference": {
    "type": "reference",
    "model_name": "buffalo_l",
    "embeddings": [[512 floats], [512 floats]]
  }
}
```

| Field | Meaning |
|---|---|
| `reference` | **Send this object over the WebSocket unchanged** (step 4). Store `reference.embeddings` as the user's enrollment. |
| `count` / `failed` | Photos that produced a vector / photos that were skipped |
| `results[i]` | One entry per uploaded file, in upload order |
| `results[i].embedding_index` | Position of this photo's vector in `reference.embeddings` |
| `results[i].det_score` | Face detector confidence (0–1). Below ~0.6 usually means a blurry, dark or angled photo; consider retaking it. |
| `results[i].bbox` | Face box `[x1, y1, x2, y2]` in pixels of the image after downscaling to 960 px (`image_size`) |
| `max_pair_distance` | Largest cosine distance between any two accepted photos (0 for a single photo) |

If some photos fail, the request still succeeds and returns vectors for the
photos that worked. Check `failed` and decide whether to ask for retakes.

**Errors**

| Status | Body | Meaning |
|---|---|---|
| 400 | `no_images` | No file in the request, or not `multipart/form-data` |
| 400 | (multipart error) | More than 10 files |
| 401 | `Invalid API key` | Missing or wrong `x-api-key` |
| 413 | `request_too_large` | Declared body larger than 10 × ~2 MB |
| 422 | `{"error": "no_usable_face", "results": [...]}` | No photo produced a vector; see each `results[i].error` |
| 422 | `{"error": "faces_do_not_match", "max_pair_distance": 0.71, "limit": 0.6, "results": [...]}` | The photos look like **different people**. Nothing is returned, because any vector in a reference set can pass verification. |
| 429 / 503 / 504 | | Server busy or timed out; retry later |

Per-photo `results[i].error` values:

| Error | Meaning |
|---|---|
| `exactly_one_face_required` | No face, or more than one face, in that photo |
| `cannot_decode_image` | Not a valid JPEG/PNG, or larger than 4 megapixels |
| `file_too_large` | Larger than 2 MB |
| `empty_file` | Zero bytes |

The different-people limit is set by `VECTOR_MAX_PAIR_DISTANCE` in the
server's `.env` (default `0.60`). It is not yet calibrated: tune it with real
photos.

**Python**

```python
import requests

files = [("images", open(path, "rb")) for path in ["front.jpg", "front_daylight.jpg"]]
r = requests.post("https://<host>/vectors", headers={"x-api-key": API_KEY},
                  files=files, timeout=60)
r.raise_for_status()
body = r.json()
reference = body["reference"]          # send as-is over /ws/stream
for item in body["results"]:
    if not item["ok"]:
        print("retake", item["filename"], item["error"])
```

**JavaScript (server side, e.g. Node 18+)**

```js
const form = new FormData();
for (const file of files) form.append("images", file);   // Blob/File objects
const r = await fetch("https://<host>/vectors", {
  method: "POST", headers: { "x-api-key": API_KEY }, body: form,
});
const body = await r.json();
if (!r.ok) throw new Error(JSON.stringify(body.detail));
const reference = body.reference;
```

Do not call `/vectors` directly from browser code, because that would expose
the API key. Upload the photos to your own backend and call it from there.

### 2b. `POST /embed`: one base64 photo (older endpoint)

```bash
curl -X POST https://<host>/embed \
  -H "x-api-key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 -w0 photo.jpg)\"}"
```

```json
{ "model": "buffalo_l", "dim": 512, "embedding": [0.0123, -0.0456, ...] }
```

| Status | Meaning |
|---|---|
| 400 `cannot_decode_image` | Not a valid JPEG/PNG, or larger than 2 MB / 4 MP |
| 422 `exactly_one_face_required` | Zero faces or more than one face in the photo |
| 429 / 503 / 504 | Server busy or timed out; retry later |

---

## 3. Open the WebSocket and turn the challenge off

```
wss://<host>/ws/stream
Header: x-api-key: <API_KEY>
```

A wrong or missing key closes the socket with code **1008**. If the server is
full, it closes with code **1013**.

Send this first:

```json
{ "type": "options", "challenge": false }
```

Reply:

```json
{ "type": "options_ok", "challenge": false, "policy": "eased", "stage": "antispoof" }
```

You can instead put `"challenge": false` on the `reference` message (or on any
JSON `frame` message). The effect is the same. Changing the mode restarts the
evidence collected so far, so set it **before** sending frames.

---

## 4. Send the reference

If you used `POST /vectors`, send its `reference` object exactly as returned.
Otherwise, build the message yourself:

```json
{ "type": "reference", "embedding": [512 floats], "model_name": "buffalo_l" }
```

or several vectors (up to 10; the best match counts):

```json
{ "type": "reference", "embeddings": [[512 floats], [512 floats]] }
```

`model_name` is optional. If you send it, it must be `buffalo_l`.

Reply:

```json
{ "type": "reference_ok", "count": 1, "challenge": false, "policy": "eased" }
```

Possible errors: `reference_missing_embedding`, `too_many_embeddings`,
`invalid_embedding`, `embedding_must_have_512_values`,
`reference_model_mismatch`.

---

## 5. Stream camera frames

Send each frame in one of two forms:

- **Binary message:** the raw JPEG bytes. Recommended: smaller, with no base64
  step.
- **Text message:** `{"type": "frame", "frame": "<base64 JPEG>"}`. A
  `data:image/jpeg;base64,...` prefix is accepted.

Frame rules:

| Rule | Limit | What happens if broken |
|---|---|---|
| Rate | at most 10 fps (`MAX_FRAME_FPS`); send ~8 fps | `{"type":"throttled","retry_after_ms":N}`; frame ignored |
| Size | ≤ 2 MB, ≤ 4 megapixels | `cannot_decode_frame` error |
| Resolution | 640×480 is enough; larger is downscaled to 960 px | none |
| Orientation | send the **original, unmirrored** image | mirror only your on-screen preview |
| Uniqueness | every frame must be a fresh camera capture | a repeated image → `frame_rejected`; 3 in a row → session fails with `repeated_frames_detected` |
| One face | exactly one face in view | none |

### Per-frame reply: `ack`

When no face is visible:

```json
{ "type": "ack", "face_found": false, "face_verified": false,
  "no_face_remaining_seconds": 3.6, "challenge": false, "policy": "eased" }
```

When a face is visible:

```json
{
  "type": "ack",
  "frame_index": 7,
  "face_found": true,
  "is_real": true,
  "score": 0.97,
  "reason": "real",
  "face_matches": 1,
  "face_verified": false,
  "identity_pending": true,
  "identity_checks": 2,
  "identity": { "checked": false, "model": "buffalo_l", "distance": 0.31,
                "best_distance": 0.29, "similarity": 0.69, "threshold": 0.45, ... },
  "decision": { "ready": false, "ok": false, "reason": "collecting:7/10", ... },
  "challenge": false,
  "policy": "eased",
  "remaining_seconds": 52.4
}
```

Fields to show in a UI:

- `face_found`: ask the user to look at the camera when this is `false`.
- `decision.reason`: liveness progress, e.g. `collecting:7/10`.
- `face_verified`: becomes `true` once identity has passed.

You do not need to act on the other fields. Keep sending frames until
`final` arrives.

---

## 6. The final result

The server sends exactly one `final` message, then stops processing frames.
Close the socket after it arrives.

Success:

```json
{
  "type": "final",
  "ok": true,
  "reason": "verification_complete",
  "elapsed_seconds": 2.14,
  "decision": {
    "liveness": true,
    "face_verified": true,
    "identity": { "model": "buffalo_l", "checks": 3, "distance": 0.27,
                  "best_distance": 0.25, "threshold": 0.45, ... },
    "challenge": false,
    "policy": "eased",
    "action": null,
    "challenge_results": {
      "face_recognition": { "passed": true, "reason": "face_matched", ... },
      "antispoof":        { "passed": true, "reason": "liveness_passed", ... }
    }
  }
}
```

**Only `ok: true` means the user is verified.** Failure reasons:

| `reason` | Meaning |
|---|---|
| `face_not_matched` | Liveness passed, but after 8 identity checks the face did not match the reference |
| `screen_replay_detected` | Frames look like a photo or screen |
| `repeated_frames_detected` | The same image was sent 3+ times in a row |
| `no_face_timeout` | No usable face for 5 seconds |
| `timeout` | Connection exceeded 60 seconds (`MAX_CONNECTION_SECONDS`) |
| `liveness_error` / `identity_error` / `server_error` | Internal failure; retry |

To try again on the same socket, send `{"type": "reset"}` (reply: `reset_ok`).
The reference and the no-challenge setting are kept. To end the session
early, send `{"type": "close"}`.

---

## Thresholds

| | Challenge on (`strict`) | Challenge off (`eased`) | `.env` override (eased) |
|---|---|---|---|
| Liveness window | 20 frames | 10 frames | `NO_CHALLENGE_WINDOW_SIZE` |
| Real frames needed | 16 | 8 | `NO_CHALLENGE_MIN_REAL_FRAMES` |
| Min average score | 0.90 | 0.80 | `NO_CHALLENGE_MIN_AVG_SCORE` |
| Min real ratio | 0.80 | 0.75 | `NO_CHALLENGE_REAL_RATIO` |
| Consecutive face matches | 3 | 2 | `NO_CHALLENGE_FACE_MATCHES` |
| Max cosine distance | 0.40 | 0.45 | `NO_CHALLENGE_FACE_DISTANCE` |
| Neutral hold + action | yes | no | none |

Identity only counts on frames that the anti-spoof model calls real, so a photo
of the person cannot supply the matches. Without the challenge, however, there
is no action to defeat a high-quality video replay. Use this mode only where
that risk is acceptable.

---

## Example: Python

```bash
pip install "websockets>=14,<18" opencv-python
```

```python
import asyncio, json, os
import cv2
import websockets

URL = "wss://<host>/ws/stream"
API_KEY = os.environ["SPOOF_API_KEY"]
# From POST /vectors: body["reference"]["embeddings"]
# (or a single vector from POST /embed or the FACE API: [EMBEDDING])
EMBEDDINGS = [[...]]


async def verify() -> dict:
    async with websockets.connect(URL, additional_headers={"x-api-key": API_KEY},
                                  max_size=None) as ws:
        await ws.send(json.dumps({"type": "options", "challenge": False}))
        print(await ws.recv())                       # options_ok
        await ws.send(json.dumps({"type": "reference", "embeddings": EMBEDDINGS}))
        reply = json.loads(await ws.recv())
        if reply["type"] != "reference_ok":
            raise RuntimeError(reply)

        cam = cv2.VideoCapture(0)
        try:
            while True:
                ok, frame = cam.read()                # unmirrored frame
                if not ok:
                    raise RuntimeError("camera read failed")
                jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
                await ws.send(jpeg.tobytes())         # binary frame
                msg = json.loads(await ws.recv())
                if msg["type"] == "final":
                    return msg
                if msg["type"] == "ack":
                    print(msg.get("decision", {}).get("reason"),
                          "verified" if msg["face_verified"] else "")
                await asyncio.sleep(1 / 8)            # ~8 fps
        finally:
            cam.release()


result = asyncio.run(verify())
print("PASSED" if result["ok"] else f"FAILED: {result['reason']}")
```

This sends one frame and then waits for its reply, which keeps the client
simple. To get the full frame rate, send and receive in two separate tasks
(see [scripts/test_spoof_camera.py](scripts/test_spoof_camera.py), and set
`USE_CHALLENGE = False` there).

## Browsers

Browsers cannot set the `x-api-key` header on a WebSocket. Do not put the API
key in front-end code. Route the browser through a backend that adds the
header, as [scripts/serve_spoof_web.py](scripts/serve_spoof_web.py) does, and
send `{"type":"options","challenge":false}` through it in the same way.
