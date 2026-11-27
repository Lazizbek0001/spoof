# Challenge-time replay protection

Review branch: `codex/challenge-replay-protection`.
Based on `Lazizbek0001/spoof` commit `2796a9d99846bd4a9c46269a3396391211047ac8`.
Implementation and validation notes for the reviewed change.

## Behavior

The existing preflight still checks identity and a 20-frame anti-spoof window.
During the challenge, MiniFASNet and MediaPipe now analyze the same decoded frame
concurrently. Preflight liveness evidence is cleared when the challenge starts;
success requires a fresh challenge window, the action sequence, and identity
verification on the final frame.

There are three random prompts by default. Each prompt requires two neutral
frames (face centered, both eyes open, no smile), followed by at least two
matching frames spanning at least 0.2 seconds. Adjacent prompts differ.
Return to neutral before every prompt; keep the final action until the server
reports completion if it is still collecting liveness frames.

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

## Optional challenge and the two verification policies

The challenge stage can be skipped per connection. Without it the session ends
after anti-spoof and identity alone, and those two checks use the eased policy;
with it they use the strict policy, which is unchanged from the original flow.

| Threshold | Strict (challenge on) | Eased (challenge off) | Env for eased |
| --- | --- | --- | --- |
| Liveness window (frames) | 20 | 10 | `NO_CHALLENGE_WINDOW_SIZE` |
| Real frames in window | 16 | 8 | `NO_CHALLENGE_MIN_REAL_FRAMES` |
| Min average real score | 0.90 | 0.80 | `NO_CHALLENGE_MIN_AVG_SCORE` |
| Real ratio | 0.80 | 0.75 | `NO_CHALLENGE_REAL_RATIO` |
| Consecutive identity matches | 3 | 2 | `NO_CHALLENGE_FACE_MATCHES` |
| Identity cosine distance | model default (0.30) | 0.35 | `NO_CHALLENGE_FACE_DISTANCE` |

Server settings: `CHALLENGE_DEFAULT=1` is the mode a connection starts in and
`CHALLENGE_CLIENT_CHOICE=1` lets a client change it. Set it to `0` to pin every
connection to the default. `IDENTITY_MAX_CHECKS=8` is how many completed
identity checks without a match fail the attempt once liveness holds.

Client side, any of these selects the mode; a change restarts the evidence:

```json
{"type": "options", "challenge": false}
{"type": "reference", "embedding": [...], "challenge": false}
{"type": "frame", "frame": "<base64>", "session_id": "...", "challenge": false}
```

Replies (`options_ok`, `reference_ok`, `reset_ok`, every `ack`, and `final.decision`)
carry `challenge` and `policy` (`"strict"` or `"eased"`). Without the challenge
the first and only success event is `final` with `ok=true`; `liveness_passed`
and the action events are never sent.

Skipping the challenge removes the strongest replay defence and loosens the
remaining two, so only allow it for flows that accept that trade.

## Latency changes

- Stage 1 identity (DeepFace) never blocks the per-frame `ack`. One check
  runs in the background at a time and its verdict is folded in on the first
  frame after it completes, so the client keeps streaming (and can show
  "verifying identity") while the recogniser works. The match streak still
  counts only frames the anti-spoof model called real. `ack` now carries
  `identity_pending` and `identity_checks`. Measured on a CPU-only host, the
  ack went from one DeepFace latency per frame (seconds) to ~90 ms.
- When liveness is satisfied but identity is not yet, the session keeps
  collecting (the window keeps sliding) instead of failing at once; it fails
  with `face_not_matched` after `IDENTITY_MAX_CHECKS` completed checks.
- Challenge-time identity checks (every fifth frame and the step-completing
  frame) run inside the same gather as anti-spoof and MediaPipe instead of
  after them. The completing frame is predicted from the match count.
- Decode and fingerprint run in one CPU-pool job. JPEG frames larger than
  `MAX_FRAME_SIDE` decode at a reduced DCT scale (`Image.draft`), so a
  1080p-4K camera frame no longer gets fully decoded only to be shrunk.
- `RECOG_DETECTOR` selects the DeepFace detector for both the stream and
  `POST /embed` (default `retinaface`; vectors must come from the same one).

## Client protocol update required

There is no client application in this repository. The initial
`liveness_passed` event still starts the first action for compatibility. It is
a preflight result, not verification success.

Handle:
- `liveness_passed`: show `action`, instruct the person to return to neutral first.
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
    showPrompt(currentAction, "Return to neutral, then perform the action");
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
For an immediate single-prompt rollout, `CHALLENGE_STEPS=1` preserves the number
of prompts while retaining concurrent checks and the neutral transition.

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
| `CHALLENGE_STEPS` | 3 |
| `CHALLENGE_DEFAULT` | 1 (challenge on unless the client opts out) |
| `CHALLENGE_CLIENT_CHOICE` | 1 (client may send `"challenge": bool`) |
| `IDENTITY_MAX_CHECKS` | 8 |
| `RECOG_DETECTOR` | retinaface |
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

All 34 tests passed locally, including six optional vision smoke tests.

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
