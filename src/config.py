import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True, slots=True)
class Settings:
    api_key: str = os.getenv("API_KEY", "").strip()

    max_connection_seconds: float = _float("MAX_CONNECTION_SECONDS", 60.0)
    max_sessions: int = _int("MAX_SESSIONS", 200)

    # Thread pools. CPU: decode, face bbox, crops, MediaPipe.
    # Recognition: one shared InsightFace model; avoid excess queued work.
    cpu_workers: int = _int("CPU_WORKERS", min(4, max(2, (os.cpu_count() or 4) - 1)))
    recog_workers: int = _int("RECOG_WORKERS", 2)

    # Anti-spoof GPU micro-batching
    max_batch: int = _int("MAX_BATCH", 64)
    max_batch_wait_ms: float = _float("MAX_BATCH_WAIT_MS", 8.0)

    # Bound allocations and work before inference.
    max_frame_fps: float = _float("MAX_FRAME_FPS", 10.0)
    max_frame_bytes: int = _int("MAX_FRAME_BYTES", 2 * 1024 * 1024)
    max_frame_pixels: int = _int("MAX_FRAME_PIXELS", 4_000_000)
    max_frame_side: int = _int("MAX_FRAME_SIDE", 960)
    challenge_steps: int = 1  # One random challenge per verification.
    preparation_seconds: float = 3.0
    no_face_seconds: float = 5.0
    neutral_frames_required: int = 2
    min_action_seconds: float = 0.2
    identity_check_interval: int = 5
    max_consecutive_spoof_frames: int = 3

    def __post_init__(self):
        for name in ("max_connection_seconds", "max_sessions", "cpu_workers", "recog_workers",
                     "max_batch", "max_frame_fps", "max_frame_bytes", "max_frame_pixels",
                     "max_frame_side", "challenge_steps", "identity_check_interval"):
            value = getattr(self, name)
            if not 0 < value < float("inf"):
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.max_batch_wait_ms < float("inf"):
            raise ValueError("max_batch_wait_ms must be finite and nonnegative")

    # Liveness window
    window_size: int = 20
    min_real_frames: int = 16
    min_avg_score: float = 0.90
    required_real_ratio: float = 0.80

    # Identity: consecutive matching frames, taken from the anti-spoof frames.
    face_matches_required: int = 3
    # Challenge: consecutive frames in which the action is detected.
    action_matches_required: int = 2


settings = Settings()

if not settings.api_key:
    raise RuntimeError("API_KEY is not configured. Add API_KEY=... to your .env file.")
