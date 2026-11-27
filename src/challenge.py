"""Challenge policy: pure Python, independent of transport and inference."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from random import SystemRandom

ACTIONS = ("turn_left", "turn_right", "close_left_eye", "close_right_eye", "smile")


class ReplayGuard:
    """Bounded exact-thumbnail history. A repeated sequence cannot earn evidence.

    This detects repeated decoded images, not every physical screen replay.
    Fresh camera images generally contain sensor noise; near duplicates are
    deliberately not rejected because a person can legitimately remain still.
    """

    def __init__(self, history_size: int = 128, reject_after: int = 3):
        self._history = deque()
        self._seen: dict[bytes, int] = {}
        self.history_size = history_size
        self.reject_after = reject_after
        self.repeated = 0

    def observe(self, fingerprint: bytes) -> tuple[bool, bool]:
        duplicate = fingerprint in self._seen
        self.repeated = self.repeated + 1 if duplicate else 0
        if len(self._history) >= self.history_size:
            oldest = self._history.popleft()
            self._seen[oldest] -= 1
            if not self._seen[oldest]:
                del self._seen[oldest]
        self._history.append(fingerprint)
        self._seen[fingerprint] = self._seen.get(fingerprint, 0) + 1
        return duplicate, self.repeated >= self.reject_after


@dataclass(frozen=True, slots=True)
class ChallengeProgress:
    neutral_ready: bool
    matches: int
    step_complete: bool
    sequence_complete: bool


class ChallengeSequence:
    """Unpredictable ordered prompts, each requiring a fresh neutral transition."""

    def __init__(self, *, steps=1, neutral_frames=2, action_frames=2,
                 min_action_seconds=0.2, actions=None):
        if steps < 1 or neutral_frames < 1 or action_frames < 1 or min_action_seconds < 0:
            raise ValueError("Invalid challenge configuration")
        self.steps = steps
        self.neutral_frames = neutral_frames
        self.action_frames = action_frames
        self.min_action_seconds = min_action_seconds
        self._random = SystemRandom()
        self._actions = iter(actions) if actions is not None else None
        self.completed: list[str] = []
        self.action = self._next()
        self.interrupt()

    def _next(self):
        action = (next(self._actions) if self._actions is not None else
                  self._random.choice([a for a in ACTIONS if not self.completed or a != self.completed[-1]]))
        if action not in ACTIONS:
            raise ValueError("Unsupported action")
        return action

    def interrupt(self):
        self.neutral_count = 0
        self.matches = 0
        self.action_started = None

    def observe(self, *, detected: bool, face_found: bool, neutral: bool,
                trusted: bool, now: float) -> ChallengeProgress:
        if not trusted or not face_found:
            self.interrupt()
            return self._progress(False)
        if self.neutral_count < self.neutral_frames:
            self.neutral_count = self.neutral_count + 1 if neutral else 0
            return self._progress(False)
        if not detected:
            self.matches = 0
            self.action_started = None
            return self._progress(False)
        if self.action_started is None:
            self.action_started = now
        self.matches += 1
        complete = (self.matches >= self.action_frames and
                    now - self.action_started >= self.min_action_seconds)
        return self._progress(complete)

    def may_complete(self) -> bool:
        """True when a detected action on the next frame could finish this step.

        Lets the caller start the identity check for that frame concurrently
        instead of after the action result is known.
        """
        return (self.neutral_count >= self.neutral_frames
                and self.matches + 1 >= self.action_frames)

    def _progress(self, complete):
        return ChallengeProgress(
            self.neutral_count >= self.neutral_frames, self.matches, complete,
            complete and len(self.completed) + 1 >= self.steps,
        )

    def advance(self):
        self.completed.append(self.action)
        if len(self.completed) < self.steps:
            self.action = self._next()
            self.interrupt()
