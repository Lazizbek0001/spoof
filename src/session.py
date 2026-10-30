from __future__ import annotations

import asyncio

import numpy as np
from fastapi import WebSocket

from src.challenge import ChallengeSequence, ReplayGuard
from src.config import settings
from src.concurrency import gather_checks
from src.frame_security import frame_fingerprint
from src.helpers import antispoof, decode_frame, receive_message, run_in_pool
from src.liveness import LivenessSession

STAGE_ANTISPOOF = "antispoof"   # liveness + identity, from the same frames
STAGE_ACTION = "action"         # one random challenge

MAX_REFERENCE_VECTORS = 10


class Session:
    """
    Protocol (client -> server):
      {"type": "reference", "embedding": [512 floats]}            one vector
      {"type": "reference", "embeddings": [[...], [...]]}         several (best match wins)
      {"type": "frame", "frame": "<base64 jpeg>", "session_id": "..."}   or raw JPEG bytes
      {"type": "reset"} / {"type": "close"}

    A reference must arrive before the first frame. It survives reset and
    session_id changes; sending a new "reference" replaces it.
    """

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.state = ws.app.state
        self.loop = asyncio.get_running_loop()
        self.started = self.loop.time()
        self.deadline = self.started + settings.max_connection_seconds
        self.session_id: str | None = None
        self.references: np.ndarray | None = None   # (N, 512), normalised
        self.last_frame_at = float('-inf')
        self.replay_guard = ReplayGuard()
        self.reset()

    def reset(self) -> None:
        self.stage = STAGE_ANTISPOOF
        self.frame_index = 0
        self.liveness = LivenessSession(
            window_size=settings.window_size,
            min_real_frames=settings.min_real_frames,
            min_avg_score=settings.min_avg_score,
            required_real_ratio=settings.required_real_ratio,
        )
        self.face_matches = 0
        self.identity_verified = False
        self.last_distance: float | None = None
        self.challenge = ChallengeSequence(
            steps=settings.challenge_steps,
            neutral_frames=settings.neutral_frames_required,
            action_frames=settings.action_matches_required,
            min_action_seconds=settings.min_action_seconds,
        )
        self.action = self.challenge.action
        self.action_matches = 0
        self.spoof_streak = 0
        self.results: dict[str, dict] = {}

    @property
    def remaining(self) -> float:
        return max(0.0, self.deadline - self.loop.time())

    @property
    def elapsed(self) -> float:
        return self.loop.time() - self.started

    # -- messages -------------------------------------------------------

    async def send(self, **payload) -> None:
        await self.ws.send_json(payload)

    async def final(self, ok: bool, reason: str) -> None:
        await self.send(
            type="final", ok=ok, reason=reason,
            elapsed_seconds=round(self.elapsed, 2),
            decision={
                "liveness": self.results.get("antispoof", {}).get("passed", False),
                "face_verified": self.identity_verified,
                "action": self.action,
                "challenge_results": self.results,
            },
        )

    async def fail(self, challenge: str, reason: str, **details) -> None:
        self.results[challenge] = {"passed": False, "reason": reason, "details": details}
        await self.final(False, reason)

    def passed(self, challenge: str, reason: str, **details) -> None:
        self.results[challenge] = {"passed": True, "reason": reason, "details": details}

    # -- reference vectors ----------------------------------------------

    def set_reference(self, message: dict) -> str | None:
        """Returns an error code, or None on success."""
        model = message.get("model_name", message.get("model"))
        if model is not None and model != self.state.recognizer.MODEL:
            return "reference_model_mismatch"
        vectors = message.get("embeddings")
        if vectors is None and message.get("embedding") is not None:
            vectors = [message["embedding"]]
        if not isinstance(vectors, list) or not vectors:
            return "reference_missing_embedding"
        if len(vectors) > MAX_REFERENCE_VECTORS:
            return "too_many_embeddings"

        recognizer = self.state.recognizer
        try:
            rows = [recognizer.normalize(v) for v in vectors]
        except (ValueError, TypeError):
            return "invalid_embedding"
        if any(r.shape != (recognizer.DIM,) for r in rows):
            return f"embedding_must_have_{recognizer.DIM}_values"

        self.references = np.stack(rows)
        # New reference: invalidate evidence for the previous identity.
        self.reset()
        return None

    # -- model calls ----------------------------------------------------

    async def check_liveness(self, frame) -> dict:
        return await antispoof(frame, self.state.cpu_pool, self.state.batcher, self.remaining)

    async def check_identity(self, frame) -> dict | None:
        """None = no face detected in the frame."""
        try:
            return await run_in_pool(
                self.state.recog_pool, self.state.recognizer.verify,
                self.references, frame, timeout=self.remaining,
            )
        except ValueError:
            return None

    # -- main loop ------------------------------------------------------

    async def run(self) -> None:
        try:
            while self.remaining > 0:
                message = await receive_message(self.ws, self.remaining)
                kind = message.get("type")

                if kind == "close":
                    return
                if kind == "reset":
                    self.session_id = None
                    self.reset()
                    await self.send(type="reset_ok", stage=self.stage)
                    continue
                if kind == "reference":
                    error = self.set_reference(message)
                    if error:
                        await self.send(type="error", message=error)
                    else:
                        await self.send(type="reference_ok", count=len(self.references))
                    continue
                if kind != "frame":
                    await self.send(type="error", message=f"unknown_type:{kind}")
                    continue
                if self.references is None:
                    await self.send(type="error", message="reference_required")
                    continue

                # Binary frames carry no session id: keep the current one.
                sid = str(message.get("session_id") or self.session_id or "default")
                if sid != self.session_id:
                    self.session_id = sid
                    self.reset()

                now = self.loop.time()
                if now - self.last_frame_at < 1.0 / settings.max_frame_fps:
                    await self.send(type="throttled", retry_after_ms=round(
                        1000 * (1.0 / settings.max_frame_fps - now + self.last_frame_at)))
                    continue
                self.last_frame_at = now
                frame = await run_in_pool(
                    self.state.cpu_pool, decode_frame, message.get("frame"), timeout=self.remaining
                )
                if frame is None:
                    await self.send(type="error", message="cannot_decode_frame")
                    continue

                fingerprint = await run_in_pool(
                    self.state.cpu_pool, frame_fingerprint, frame, timeout=self.remaining
                )
                duplicate, replayed = self.replay_guard.observe(fingerprint)
                if replayed:
                    await self.fail("antispoof", "repeated_frames_detected")
                    return
                if duplicate:
                    self.face_matches = 0
                    self.challenge.interrupt()
                    await self.send(type="frame_rejected", reason="duplicate_frame")
                    continue

                self.frame_index += 1
                done = await (
                    self.stage_antispoof(frame) if self.stage == STAGE_ANTISPOOF
                    else self.stage_action(frame)
                )
                if done:
                    return

            await self.fail(self.stage, "timeout", max_seconds=settings.max_connection_seconds)
        except asyncio.TimeoutError:
            await self.fail(self.stage, "timeout", max_seconds=settings.max_connection_seconds)

    # -- stage 1: anti-spoof + identity on the same frames ---------------

    async def stage_antispoof(self, frame) -> bool:
        need_identity = not self.identity_verified
        try:
            live, identity = await gather_checks(
                self.check_liveness(frame),
                self.check_identity(frame) if need_identity else asyncio.sleep(0),
            )
        except asyncio.TimeoutError:
            raise
        except Exception as exc:
            await self.fail("antispoof", "liveness_error", error=str(exc))
            return True

        decision = self.liveness.add(
            is_real=live["is_real"], score=live["score"],
            reason=live["reason"], frame_index=self.frame_index,
        )

        # Identity counts only on frames the anti-spoof model calls real,
        # so a photo of the victim cannot supply the matches.
        if need_identity:
            if live["is_real"] and identity and identity["verified"]:
                self.face_matches += 1
                self.last_distance = identity["distance"]
            else:
                self.face_matches = 0
            if self.face_matches >= settings.face_matches_required:
                self.identity_verified = True
                self.passed("face_recognition", "face_matched",
                            matches=self.face_matches, distance=self.last_distance)

        await self.send(
            type="ack", frame_index=self.frame_index,
            is_real=live["is_real"], score=live["score"], reason=live["reason"],
            face_matches=self.face_matches, face_verified=self.identity_verified,
            decision=decision, remaining_seconds=round(self.remaining, 2),
        )

        if decision.get("reason") == "screen_replay_detected":
            await self.fail("antispoof", "screen_replay_detected", decision=decision)
            return True

        if decision.get("ready") and decision.get("ok"):
            self.passed("antispoof", "liveness_passed",
                        **{k: decision.get(k) for k in ("real_count", "fake_count", "real_ratio", "avg_score")})
            if not self.identity_verified:
                await self.fail("face_recognition", "face_not_matched", matches=self.face_matches)
                return True
            self.stage = STAGE_ACTION
            # Only challenge frames may supply challenge liveness evidence.
            self.liveness = LivenessSession(
                window_size=settings.window_size,
                min_real_frames=settings.min_real_frames,
                min_avg_score=settings.min_avg_score,
                required_real_ratio=settings.required_real_ratio,
            )
            await self.send(type="liveness_passed", ok=True, next_stage=STAGE_ACTION, action=self.action)

        return False

    # -- challenge: anti-spoof and actions on the SAME frames -------------

    async def stage_action(self, frame) -> bool:
        try:
            live, result = await gather_checks(
                self.check_liveness(frame),
                run_in_pool(
                    self.state.cpu_pool, self.state.face_analyzer.check_action,
                    frame, self.action, timeout=self.remaining,
                ),
            )
            decision = self.liveness.add(
                is_real=live["is_real"], score=live["score"],
                reason=live["reason"], frame_index=self.frame_index,
            )
            if decision.get("reason") == "screen_replay_detected":
                await self.fail("antispoof", "screen_replay_detected", decision=decision)
                return True

            analysis = result.get("analysis") or {}
            trusted = bool(live["is_real"] and live["score"] >= settings.min_avg_score)
            model_fake = not live["is_real"] and live["reason"].startswith("label=")
            self.spoof_streak = self.spoof_streak + 1 if model_fake else 0
            if self.spoof_streak >= settings.max_consecutive_spoof_frames:
                await self.fail("antispoof", "spoof_detected")
                return True

            neutral = bool(
                analysis.get("face_found") and analysis.get("head_direction") == "center"
                and not analysis.get("left_eye_closed")
                and not analysis.get("right_eye_closed")
                and not analysis.get("smiling")
            )
            progress = self.challenge.observe(
                detected=bool(result["ok"]), face_found=bool(analysis.get("face_found")),
                neutral=neutral, trusted=trusted, now=self.loop.time(),
            )
            self.action_matches = progress.matches
            if trusted and (progress.step_complete or
                            self.frame_index % settings.identity_check_interval == 0):
                identity = await self.check_identity(frame)
                if not (identity and identity["verified"]):
                    self.identity_verified = False
                    await self.fail("face_recognition", "identity_mismatch")
                    return True

            completed = progress.step_complete and (
                not progress.sequence_complete or bool(decision.get("ok"))
            )
            await self.send(
                type="action_result", action=self.action, detected=bool(result["ok"]),
                reason=("liveness_pending" if progress.step_complete and not completed
                        else result.get("reason")),
                match_count=self.action_matches,
                required_matches=settings.action_matches_required,
                action_completed=completed, analysis=analysis,
                neutral_ready=progress.neutral_ready,
                step=len(self.challenge.completed) + 1,
                total_steps=settings.challenge_steps,
                is_real=live["is_real"], score=live["score"],
                liveness_reason=live["reason"], decision=decision,
            )
            if not completed:
                return False

            self.passed(
                f"challenge_{len(self.challenge.completed) + 1}", "action_detected",
                action=self.action, matches=self.action_matches,
            )
            self.challenge.advance()
            if not progress.sequence_complete:
                self.action = self.challenge.action
                self.action_matches = 0
                await self.send(
                    type="challenge_next", stage=STAGE_ACTION, action=self.action,
                    step=len(self.challenge.completed) + 1,
                    total_steps=settings.challenge_steps, instruction="return_to_neutral",
                )
                return False

            self.passed("antispoof", "challenge_liveness_passed", decision=decision)
            await self.final(True, "verification_complete")
            return True
        except asyncio.TimeoutError:
            raise
        except Exception:
            await self.fail("antispoof", "challenge_analysis_error")
            return True
