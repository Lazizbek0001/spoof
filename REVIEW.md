# Challenge-time replay protection

Review branch: `codex/challenge-replay-protection`.
Based on `Lazizbek0001/spoof` commit `2796a9d99846bd4a9c46269a3396391211047ac8`.
Implementation and validation notes for the reviewed change.

## Behavior

The neutral guidance lasts for a continuous 3-second neutral pose, measured by
server monotonic time rather than a 20-frame gate. The next processed frame after
the hold starts one random challenge. If no usable single face appears for 5
seconds, the session ends with `no_face_timeout`, including when frames stop.
No-face preparation frames skip recognition and anti-spoof inference.

Exactly one random prompt is issued. The preparation pose supplies its neutral
transition; there is no second neutral wait. After a missing/untrusted frame,
two fresh neutral frames are required again. The action requires two matching
frames spanning at least 0.2 seconds. Liveness evidence is retained from
preparation and updated on every challenge frame; final approval still requires
a complete passing liveness window, the action, and verified identity.

Head pose projects the MediaPipe matrix onto a proper rotation before angle
extraction. Left/right use anatomical directions on unmirrored input; turns are
measured relative to the average of the last 15 neutral-pose yaw readings.
Real camera direction and accuracy must still be checked after deployment.

Only frames classified live at score >= 0.90 can advance an action.
Screen evidence classified as a hard replay rejects the attempt; three consecutive
model-classified fake frames also reject it. No-face frames interrupt the current
action transition. Identity is checked every fifth accepted challenge frame
when trusted and on every proposed step completion.

Decoded 64x64 color thumbnails are fingerprinted. Duplicate images earn no evidence;
three consecutive duplicate observations reject static and looping submissions.
History is capped at 128 fingerprints and persists across resets and session-id
changes within the connection. A reference replacement clears identity/challenge
evidence. Multi-face frames are excluded by the three face pipelines. A left/right
wink requires the other eye to remain open.

## Client protocol update required

Desktop and browser test clients are included under `scripts/`. The legacy
`liveness_passed` event starts the action for compatibility; it now indicates
preparation completion, not a liveness verdict. Inspect `liveness_complete` for
the current window and accept only `final.ok=true`.

Handle:
- `ack`: display `preparation_remaining_seconds`; when `face_found=false`, display
  `no_face_remaining_seconds`.
- `liveness_passed`: show `action` immediately when `neutral_ready=true`.
- `action_result`: display progress; `neutral_ready=false` means return to neutral.
  `step`, `total_steps`, `decision`, `score`, and `liveness_reason` expose progress.
- `challenge_next`: show the new `action` and return-to-neutral instruction.
- `throttled`: wait `retry_after_ms` before the next frame.
- `frame_rejected`: discard that frame and capture a fresh one.
- `final`: only `ok=true` grants verification success. Close capture on any final.

Send binary JPEG frames sequentially, normally at 5-10 fps. Wait for a reply
before sending another frame; do not queue stale camera frames.

Example integration in an existing message handler:

```javascript
switch (message.type) {
  case "liveness_passed":
  case "challenge_next":
    currentAction = message.action;
    showPrompt(currentAction, message.neutral_ready ? "Perform the action" : "Return to neutral first");
    break;
  case "action_result":
    if (!message.neutral_ready) showStatus("Return to neutral");
    else showStatus(message.reason === "liveness_pending"
      ? "Keep the action while verification finishes"
      : "Perform the requested action");
    break;
  case "final":
    stopCamera();
    finishVerification(message.ok, message.reason);
    break;
}
```

These function names are integration placeholders; connect them to your UI.
The server fixes the challenge count at one; an old `CHALLENGE_STEPS` environment
variable no longer overrides it.

## Architecture and resources

| Module | Responsibility |
| --- | --- |
| `src/challenge.py` | Pure challenge sequence policy and bounded replay history |
| `src/frame_security.py` | OpenCV thumbnail fingerprint adapter |
| `src/session.py` | WebSocket protocol and verification orchestration |
| `src/concurrency.py` | Cancel sibling check awaiters on failure |
| `src/executors.py` | Bound submitted native jobs, even after caller timeouts |
| `src/batching.py` | Shared model batching, cancellation, and per-caller errors |
| `src/app.py` | Admission, model ownership, startup/shutdown, and HTTP endpoints |
| `face_util/` | Existing detection and MiniFASNet inference adapters |

Models remain cached and GPU work still uses one shared micro-batcher.
A frame is decoded/resized once before all analyses. CPU workers default to at
most four to avoid a detector/landmarker instance per logical CPU. Torch defaults
to two native threads; TensorFlow defaults to two intra-op and one inter-op thread.
Warmup batches are reduced to 1 and at most 8. Per-pool pending jobs are capped at
twice the worker count; capacity exhaustion fails the request rather than growing
the queue. The anti-spoof queue is bounded by the configured session count.

Native work that already started cannot be killed by cancelling an await.
It retains its executor capacity slot until it finishes. Shutdown waits for
native work before closing landmarkers, including after startup failure.
Embedding requests have admission limits and return 429/503 under load.

| Setting | Default |
| --- | --- |
| `MAX_FRAME_FPS` | 10 accepted frames/sec/connection |
| `MAX_FRAME_BYTES` | 2 MiB encoded image |
| `MAX_FRAME_PIXELS` | 4,000,000 before decompression |
| `MAX_FRAME_SIDE` | 960 decoded pixels |
| Challenge count | 1 (fixed) |
| Neutral preparation | 3 seconds |
| Missing-face timeout | 5 seconds |
| `CPU_WORKERS` | 2-4 based on available CPUs |
| `RECOG_WORKERS` | 2 |
| `TORCH_NUM_THREADS` | 2 |
| `MAX_SESSIONS` | Existing default 200; size for your actual hardware |
| `MAX_BATCH` | Existing default 64 |
| `MAX_BATCH_WAIT_MS` | Existing default 8 |

`main.py` caps WebSocket messages and sets `ws_max_queue=1`.
If launching Uvicorn yourself, also configure equivalent transport limits.
Bound HTTP request sizes at your existing reverse proxy: Pydantic field limits
apply after JSON parsing and do not replace a proxy body-size limit.

## Validation

```bash
python -m unittest discover -s tests -v
python -m compileall -q src face_util tests main.py
```

Policy/orchestration/resource tests run with standard Python without loading
vision models. Optional vision smoke tests run when NumPy, OpenCV, Pillow,
PyTorch, FastAPI and python-dotenv are installed; otherwise they explicitly skip.

Previous validation passed all 34 tests including six vision smoke tests.
For the current timing change, see `TIMING_UPDATE.md` for the latest results.

Local validation used Python 3.10 with PyTorch 2.8.0+cpu, NumPy 2.2.6 and OpenCV
4.12.0. Both bundled MiniFASNet models loaded and produced finite two-item batch
predictions. Codec tests cover byte/pixel limits, EXIF orientation, resizing,
invalid base64 and fingerprint stability across metadata changes.
The project targets Python 3.11 in Docker; the exact pinned Docker dependency
set was not installed or validated here.

## Limits and deployment review

This strengthens replay resistance; it does not prove that a feed originates
from a physical live camera. Thumbnail hashes catch exact decoded repeats,
not modified/re-encoded video or every screen recording. Randomized prompts
make prerecorded sequences less useful, but an adaptive attacker can still
respond to prompts. The existing screen heuristics and pretrained MiniFASNet
scores are not calibrated for your cameras and lighting.

Before production, validate real users and replay attempts (phone screen,
monitor, printout, different lighting), measure false accepts/rejects and GPU
latency under concurrent load. Live MediaPipe/DeepFace integration, the complete
WebSocket server, GPU inference, and camera accuracy were not exercised here.

Reference embeddings and the shared API key must come from your trusted backend.
Arbitrary client-selected references do not establish an authorized identity.
