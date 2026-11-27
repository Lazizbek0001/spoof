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


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _optional_float(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class VerificationPolicy:
    """Thresholds for the anti-spoof window and the identity check."""

    name: str
    # Liveness window
    window_size: int
    min_real_frames: int
    min_avg_score: float
    required_real_ratio: float
    # Identity: consecutive matching checks on frames the anti-spoof model calls real.
    face_matches_required: int
    # Cosine distance accepted as a match. None = the recogniser's model default.
    face_distance_threshold: float | None

    def validate(self) -> None:
        if not 0 < self.min_real_frames <= self.window_size:
            raise ValueError(f"{self.name}: min_real_frames must be in 1..window_size")
        if not 0 < self.min_avg_score <= 1 or not 0 < self.required_real_ratio <= 1:
            raise ValueError(f"{self.name}: score and ratio thresholds must be in (0, 1]")
        if self.face_matches_required < 1:
            raise ValueError(f"{self.name}: face_matches_required must be positive")
        if self.face_distance_threshold is not None and not 0 < self.face_distance_threshold < 2:
            raise ValueError(f"{self.name}: face_distance_threshold must be in (0, 2)")


# Used when the challenge runs: unchanged from the original flow.
STRICT_POLICY = VerificationPolicy(
    name="strict",
    window_size=20,
    min_real_frames=16,
    min_avg_score=0.90,
    required_real_ratio=0.80,
    face_matches_required=3,
    face_distance_threshold=None,
)

# Used when the client skips the challenge: a shorter window and softer thresholds.
EASED_POLICY = VerificationPolicy(
    name="eased",
    window_size=_int("NO_CHALLENGE_WINDOW_SIZE", 10),
    min_real_frames=_int("NO_CHALLENGE_MIN_REAL_FRAMES", 8),
    min_avg_score=_float("NO_CHALLENGE_MIN_AVG_SCORE", 0.80),
    required_real_ratio=_float("NO_CHALLENGE_REAL_RATIO", 0.75),
    face_matches_required=_int("NO_CHALLENGE_FACE_MATCHES", 2),
    face_distance_threshold=_optional_float("NO_CHALLENGE_FACE_DISTANCE") or 0.35,
)


@dataclass(frozen=True, slots=True)
class Settings:
    api_key: str = os.getenv("API_KEY", "").strip()

    max_connection_seconds: float = _float("MAX_CONNECTION_SECONDS", 60.0)
    max_sessions: int = _int("MAX_SESSIONS", 200)

    # Thread pools. CPU: decode, face bbox, crops, MediaPipe.
    # Recog: DeepFace / TensorFlow (more than 2 only adds contention).
    cpu_workers: int = _int("CPU_WORKERS", min(4, max(2, (os.cpu_count() or 4) - 1)))
    recog_workers: int = _int("RECOG_WORKERS", 2)

    # DeepFace detector used for the probe and for POST /embed (must be the same).
    recog_detector: str = os.getenv("RECOG_DETECTOR", "retinaface").strip() or "retinaface"

    # Anti-spoof GPU micro-batching
    max_batch: int = _int("MAX_BATCH", 64)
    max_batch_wait_ms: float = _float("MAX_BATCH_WAIT_MS", 8.0)

    # Bound allocations and work before inference.
    max_frame_fps: float = _float("MAX_FRAME_FPS", 10.0)
    max_frame_bytes: int = _int("MAX_FRAME_BYTES", 2 * 1024 * 1024)
    max_frame_pixels: int = _int("MAX_FRAME_PIXELS", 4_000_000)
    max_frame_side: int = _int("MAX_FRAME_SIDE", 960)

    # Challenge. CHALLENGE_DEFAULT is the mode a connection starts in;
    # CHALLENGE_CLIENT_CHOICE lets a client switch it with {"challenge": bool}.
    challenge_default: bool = _bool("CHALLENGE_DEFAULT", True)
    challenge_client_choice: bool = _bool("CHALLENGE_CLIENT_CHOICE", True)
    challenge_steps: int = _int("CHALLENGE_STEPS", 3)
    neutral_frames_required: int = 2
    min_action_seconds: float = 0.2
    identity_check_interval: int = 5
    max_consecutive_spoof_frames: int = 3

    # Stage 1 identity runs in the background; once liveness is satisfied,
    # this many completed checks without a match fails the attempt.
    identity_max_checks: int = _int("IDENTITY_MAX_CHECKS", 8)

    strict: VerificationPolicy = STRICT_POLICY
    eased: VerificationPolicy = EASED_POLICY

    # Challenge: consecutive frames in which the action is detected.
    action_matches_required: int = 2

    def __post_init__(self):
        for name in ("max_connection_seconds", "max_sessions", "cpu_workers", "recog_workers",
                     "max_batch", "max_frame_fps", "max_frame_bytes", "max_frame_pixels",
                     "max_frame_side", "challenge_steps", "identity_check_interval",
                     "identity_max_checks"):
            value = getattr(self, name)
            if not 0 < value < float("inf"):
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.max_batch_wait_ms < float("inf"):
            raise ValueError("max_batch_wait_ms must be finite and nonnegative")
        for policy in (self.strict, self.eased):
            policy.validate()
            if self.identity_max_checks < policy.face_matches_required:
                raise ValueError("identity_max_checks must be >= face_matches_required")

    def policy_for(self, challenge: bool) -> VerificationPolicy:
        return self.strict if challenge else self.eased


settings = Settings()

if not settings.api_key:
    raise RuntimeError("API_KEY is not configured. Add API_KEY=... to your .env file.")
