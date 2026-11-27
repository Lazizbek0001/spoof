"""pip install requests opencv-python websocket-client

Edit the settings below, then run: python test_spoof_camera.py
The Python client sends x-api-key directly; no browser proxy is needed.
"""
import json
import math
import queue
import threading
import time

import cv2
import requests
import websocket  # Package: websocket-client, NOT websocket.

# ================= EDIT YOUR SETTINGS =================
FACE_API_URL = "https://api-face.wcoin.uz"
USERNAME = ""
PASSWORD = ""

# Replace localhost with the host running your spoof service.
SPOOF_WS_URL = "wss://spoof.wcoin.uz/ws/stream"
SPOOF_API_KEY = ""  # Same value as API_KEY in the spoof server's .env.

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
SEND_FPS = 8
JPEG_QUALITY = 80
TEST_TIMEOUT_SECONDS = 70
EXPECTED_MODEL = "buffalo_l"
EXPECTED_DIMENSIONS = 512
# False = skip the action challenge: anti-spoof + face recognition only,
# under the server's eased thresholds (if the server allows the choice).
USE_CHALLENGE = True
# ======================================================

PROMPTS = {
    "turn_left": "Turn your head LEFT",
    "turn_right": "Turn your head RIGHT",
    "close_left_eye": "Close your LEFT eye only",
    "close_right_eye": "Close your RIGHT eye only",
    "smile": "SMILE",
}


def api_json(response, endpoint):
    if response.status_code != 200:
        raise RuntimeError(f"{endpoint}: HTTP {response.status_code}")
    data = response.json()
    if not isinstance(data, dict):
        raise RuntimeError(f"{endpoint}: expected a JSON object")
    return data


def get_face_encoding():
    with requests.Session() as session:
        login = api_json(session.post(
            FACE_API_URL.rstrip("/") + "/api/auth/login",
            data={"grant_type": "password", "username": USERNAME,
                  "password": PASSWORD},
            timeout=(5, 20), allow_redirects=False,
        ), "Login")
        token = login.get("access_token")
        if not isinstance(token, str) or not token.strip():
            raise RuntimeError("Login did not return access_token")
        if str(login.get("token_type", "bearer")).lower() != "bearer":
            raise RuntimeError("Login returned an unsupported token type")
        face = api_json(session.get(
            FACE_API_URL.rstrip("/") + "/api/me/face-encoding",
            headers={"Authorization": f"Bearer {token}"},
            timeout=(5, 20), allow_redirects=False,
        ), "Face encoding")

    vector = face.get("embedding")
    if (face.get("model_name") != EXPECTED_MODEL or
            not isinstance(vector, list) or len(vector) != EXPECTED_DIMENSIONS):
        raise RuntimeError(
            f"Model mismatch: API returned {face.get('model_name')}; "
            f"spoof expects {EXPECTED_MODEL}, {EXPECTED_DIMENSIONS} dimensions"
        )
    if not all(type(value) in (int, float) and math.isfinite(value)
               for value in vector) or not any(vector):
        raise RuntimeError("Invalid face embedding")
    print(f"Profile: {face.get('profile_id')} | Model: {face['model_name']} "
          f"| Dimensions: {len(vector)}")
    return vector


def receive_messages(ws, inbox, stop):
    try:
        while not stop.is_set():
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            if not raw:
                break
            message = json.loads(raw)
            if not isinstance(message, dict):
                raise RuntimeError("Spoof server sent an invalid message")
            inbox.put_nowait(message)
            if message.get("type") == "final":
                return
    except Exception as exc:
        if not stop.is_set():
            try:
                inbox.put_nowait({"type": "client_error", "message": str(exc)})
            except queue.Full:
                pass
    finally:
        # Separate flag avoids losing closure notification if the queue fills.
        stop.set()


def run_camera_test(embedding):
    camera = cv2.VideoCapture(CAMERA_INDEX)
    ws = None
    receiver = None
    stop = threading.Event()
    inbox = queue.Queue(maxsize=64)
    window = "Spoof test - Q / ESC to exit"
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera. Check CAMERA_INDEX")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        ok, _ = camera.read()
        if not ok:
            raise RuntimeError("Camera did not return a frame")

        print("Connecting to spoof service...")
        ws = websocket.create_connection(
            SPOOF_WS_URL, header={"x-api-key": SPOOF_API_KEY}, timeout=10,
        )
        ws.send(json.dumps({"type": "reference", "model_name": EXPECTED_MODEL,
                            "embedding": embedding, "challenge": USE_CHALLENGE}))
        reply = json.loads(ws.recv())
        if reply.get("type") != "reference_ok":
            raise RuntimeError(f"Reference rejected: {reply.get('message', reply)}")
        print(f"Mode: challenge={reply.get('challenge')} policy={reply.get('policy')}")

        ws.settimeout(1)
        receiver = threading.Thread(target=receive_messages,
                                    args=(ws, inbox, stop), daemon=True)
        receiver.start()
        started = time.monotonic()
        next_send = started
        waiting = False
        prompt = "Look at the camera with a neutral face"
        action = ""
        status = "Checking anti-spoofing and identity..."
        final = None

        while final is None:
            now = time.monotonic()
            if now - started > TEST_TIMEOUT_SECONDS:
                raise RuntimeError("Timed out waiting for the spoof result")

            while not inbox.empty():
                message = inbox.get_nowait()
                kind = message.get("type")
                if kind in ("ack", "action_result", "throttled", "frame_rejected"):
                    waiting = False
                if kind == "ack":
                    remaining = message.get("preparation_remaining_seconds", 3)
                    prompt = (f"No face: session ends in {message.get('no_face_remaining_seconds', 5)}s"
                              if message.get("face_found") is False else
                              f"Look forward, eyes open, no smile: {remaining:.1f}s")
                    status = (f"Live: {message.get('is_real')} | "
                              f"Score: {message.get('score', 0):.3f} | "
                              f"Identity: {message.get('face_verified')}")
                elif kind in ("liveness_passed", "challenge_next"):
                    action = message["action"]
                    prompt = (PROMPTS.get(action, action) if message.get("neutral_ready")
                              else "Return to neutral: center, eyes open, no smile")
                    status = "Next: " + PROMPTS.get(action, action)
                    print(f"Challenge: {action}. Return to neutral first.")
                elif kind == "action_result":
                    action = message.get("action", action)
                    prompt = (PROMPTS.get(action, action) if message.get("neutral_ready")
                              else "Return to neutral: center, eyes open, no smile")
                    if message.get("reason") == "liveness_pending":
                        prompt = "Hold this action while liveness finishes"
                    status = (f"Step {message.get('step', '?')}/{message.get('total_steps', '?')} "
                              f"| Live: {message.get('is_real')} "
                              f"| Score: {message.get('score', 0):.3f}")
                elif kind == "throttled":
                    next_send = max(next_send, now + max(0, message.get("retry_after_ms", 100)) / 1000)
                elif kind == "frame_rejected":
                    status = "Frame rejected: " + message.get("reason", "unknown")
                elif kind == "final":
                    final = message
                    break
                elif kind in ("error", "client_error"):
                    raise RuntimeError(message.get("message", "Spoof service error"))

            if final is not None:
                break
            if stop.is_set() and inbox.empty():
                raise RuntimeError("Spoof connection closed without a final result")

            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read camera frame")

            # Only mirror the preview. Send untouched pixels to the server.
            preview = cv2.flip(frame, 1)
            cv2.putText(preview, prompt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (0, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(preview, status, (12, 58), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                print("Cancelled.")
                return None
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None

            # One frame in flight: do not build a queue of stale camera images.
            if not waiting and now >= next_send:
                height, width = frame.shape[:2]
                if max(height, width) > 960:
                    scale = 960 / max(height, width)
                    frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
                encoded, jpeg = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                )
                if not encoded:
                    raise RuntimeError("JPEG encoding failed")
                ws.send_binary(jpeg.tobytes())
                waiting = True
                next_send = time.monotonic() + 1 / SEND_FPS

        print("\n" + ("PASSED" if final.get("ok") is True else "FAILED"))
        print(json.dumps(final, indent=2))
        return final
    finally:
        stop.set()
        if ws is not None:
            ws.close(timeout=1)
        if receiver is not None:
            receiver.join(timeout=2)
        camera.release()
        cv2.destroyAllWindows()


def main():
    if not USERNAME.strip() or not PASSWORD or not SPOOF_API_KEY.strip():
        print("Set USERNAME, PASSWORD, SPOOF_WS_URL and SPOOF_API_KEY at the top.")
        return 1
    if not 0 < SEND_FPS <= 10:
        print("SEND_FPS must be greater than zero and at most 10.")
        return 1
    try:
        embedding = get_face_encoding()
        result = run_camera_test(embedding)
        return 0 if result and result.get("ok") is True else 1
    except KeyboardInterrupt:
        print("\nCancelled.")
    except Exception as exc:
        print(f"Error: {exc}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
