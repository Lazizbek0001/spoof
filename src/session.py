from __future__ import annotations

import asyncio
from collections import deque

import numpy as np
from fastapi import WebSocket

from src.challenge import ChallengeSequence, ReplayGuard
from src.config import settings
from src.concurrency import gather_checks
from src.executors import CapacityError
from src.frame_security import frame_fingerprint
from src.helpers import antispoof, decode_frame, receive_message, run_in_pool
from src.liveness import LivenessSession

STAGE_ANTISPOOF = "antispoof"   # preparation: liveness + identity, from the same frames
STAGE_ACTION = "action"         # one random challenge (only when the challenge is on)

MAX_REFERENCE_VECTORS = 10


def inspect_frame(payload, analyzer=None):
    """One CPU-pool job per frame: decode/resize, fingerprint and, when the
    caller needs it, the MediaPipe face/pose analysis."""
    frame = decode_frame(payload)
    if frame is None:
        return None, None, None
    analysis = analyzer.analyze(frame).to_dict() if analyzer is not None else None
    return frame, frame_fingerprint(frame), analysis


class _IdentityError(Exception):
    """A background identity check failed for a reason other than capacity."""


class Session:
    """
    Protocol (client -> server):
      {"type": "reference", "embedding": [512 floats]}            one vector
      {"type": "reference", "embeddings": [[...], [...]]}         several (best match wins)
      {"type": "options", "challenge": false}                     skip the challenge stage
      {"type": "frame", "frame": "<base64 jpeg>", "session_id": "..."}   or raw JPEG bytes
      {"type": "reset"} / {"type": "close"}

    "challenge": bool may also ride on a "reference" or JSON "frame" message.
    With the challenge on, the strict policy applies: a timed neutral hold,
    then one random action. With it off, the eased policy applies and the
    session finishes as soon as liveness and identity hold.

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
        self.challenge_enabled = bool(settings.challenge_default)
        self.identity_task: asyncio.Task | None = None
        self.reset()

    def reset(self) -> None:
        self.stage = STAGE_ANTISPOOF
        self.policy = settings.policy_for(self.challenge_enabled)
        self.neutral_since: float | None = None
        self.neutral_yaw: float = 0.0
        self.neutral_yaws = deque(maxlen=15)
        self.face_deadline = self.loop.time() + settings.no_face_seconds
        self.frame_index = 0
        self.liveness = self.new_liveness()
        self.face_matches = 0
        self.identity_verified = False
        self.last_distance: float | None = None
        self.best_distance: float | None = None
        self.last_identity_threshold: float | None = None
        self.last_similarity: float | None = None
        self.identity_face_found: bool | None = None
        self.identity_checks = 0
        self.identity_frame_real = False  # anti-spoof verdict of the background check's frame
        self._discard_identity_task()
        self.challenge = ChallengeSequence(
            steps=settings.challenge_steps,
            neutral_frames=settings.neutral_frames_required,
            action_frames=settings.action_matches_required,
            min_action_seconds=settings.min_action_seconds,
        )
        self.action = self.challenge.action if self.challenge_enabled else None
        self.action_matches = 0
        self.spoof_streak = 0
        self.results: dict[str, dict] = {}

    def new_liveness(self) -> LivenessSession:
        return LivenessSession(
            window_size=self.policy.window_size,
            min_real_frames=self.policy.min_real_frames,
            min_avg_score=self.policy.min_avg_score,
            required_real_ratio=self.policy.required_real_ratio,
        )

    @property
    def remaining(self) -> float:
        return max(0.0, min(self.deadline, self.face_deadline) - self.loop.time())

    @property
    def elapsed(self) -> float:
        return self.loop.time() - self.started

    def observe_face(self, analysis: dict) -> bool:
        found = bool(analysis.get("face_found"))
        if found:
            self.face_deadline = self.loop.time() + settings.no_face_seconds
        return found

    @staticmethod
    def is_neutral(analysis: dict) -> bool:
        return bool(
            analysis.get("face_found") and analysis.get("head_direction") == "center"
            and not analysis.get("left_eye_closed")
            and not analysis.get("right_eye_closed") and not analysis.get("smiling")
        )

    async def deadline_failure(self) -> None:
        reason = "no_face_timeout" if self.loop.time() >= self.face_deadline else "timeout"
        await self.fail(self.stage, reason)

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
                "identity": self.identity_diagnostics(),
                "challenge": self.challenge_enabled,
                "policy": self.policy.name,
                "action": self.action,
                "challenge_results": self.results,
            },
        )

    async def fail(self, challenge: str, reason: str, **details) -> None:
        self.results[challenge] = {"passed": False, "reason": reason, "details": details}
        await self.final(False, reason)

    def passed(self, challenge: str, reason: str, **details) -> None:
        self.results[challenge] = {"passed": True, "reason": reason, "details": details}

    def record_identity(self, result: dict | None) -> None:
        """Record diagnostics even for failed matches; never alter the decision."""
        self.identity_checks += 1
        self.identity_face_found = result is not None
        self.last_distance = result.get("distance") if result else None
        self.last_identity_threshold = (
            result.get("threshold") if result else
            self.policy.face_distance_threshold
            or getattr(getattr(self.state, "recognizer", None), "threshold", None))
        self.last_similarity = result.get("similarity") if result else None
        if self.last_distance is not None:
            self.best_distance = (self.last_distance if self.best_distance is None
                                  else min(self.best_distance, self.last_distance))

    def identity_diagnostics(self) -> dict:
        return {
            "model": getattr(getattr(self.state, "recognizer", None), "MODEL", None),
            "checks": self.identity_checks,
            "face_found": self.identity_face_found,
            "distance": self.last_distance,
            "best_distance": self.best_distance,
            "similarity": self.last_similarity,
            "threshold": self.last_identity_threshold,
        }

    # -- options ----------------------------------------------------------

    def set_challenge(self, value) -> str | None:
        """Returns an error code, or None. Switching modes restarts the evidence."""
        if not isinstance(value, bool):
            return "challenge_must_be_boolean"
        if value == self.challenge_enabled:
            return None
        if not settings.challenge_client_choice:
            return "challenge_option_locked"
        self.challenge_enabled = value
        self.reset()
        return None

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
                self.references, frame, self.policy.face_distance_threshold,
                timeout=self.remaining,
            )
        except ValueError:
            return None

    # -- preparation identity: one check in flight, off the ack path ------

    def _start_identity(self, frame) -> None:
        self.identity_frame_real = False
        self.identity_task = self.loop.create_task(self.check_identity(frame))

    def _discard_identity_task(self) -> None:
        task, self.identity_task = self.identity_task, None
        if task is None:
            return
        # Retrieve the outcome so a late failure is not logged as unretrieved.
        if task.done():
            task.cancelled() or task.exception()
        else:
            task.cancel()
            task.add_done_callback(lambda t: t.cancelled() or t.exception())

    def _consume_identity(self) -> None:
        """Fold a finished background check into the match streak."""
        task = self.identity_task
        if task is None or not task.done():
            return
        self.identity_task = None
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            if isinstance(exc, (CapacityError, asyncio.TimeoutError)):
                return  # recogniser busy: try again on a later frame
            raise _IdentityError(str(exc)) from exc

        identity = task.result()
        self.record_identity(identity)
        # Identity counts only on frames the anti-spoof model calls real,
        # so a photo of the victim cannot supply the matches.
        if self.identity_frame_real and identity and identity["verified"]:
            self.face_matches += 1
        else:
            self.face_matches = 0
        if not self.identity_verified and self.face_matches >= self.policy.face_matches_required:
            self.identity_verified = True
            self.passed("face_recognition", "face_matched",
                        matches=self.face_matches, distance=self.last_distance)

    # -- main loop ------------------------------------------------------

    async def run(self) -> None:
        try:
            await self._run()
        finally:
            self._discard_identity_task()

    async def _run(self) -> None:
        try:
            while self.remaining > 0:
                message = await receive_message(self.ws, self.remaining)
                kind = message.get("type")

                if kind == "close":
                    return
                if kind == "reset":
                    self.session_id = None
                    self.reset()
                    await self.send(type="reset_ok", stage=self.stage,
                                    challenge=self.challenge_enabled, policy=self.policy.name)
                    continue
                if kind in ("options", "reference", "frame") and "challenge" in message:
                    error = self.set_challenge(message["challenge"])
                    if error:
                        await self.send(type="error", message=error)
                        continue
                if kind == "options":
                    await self.send(type="options_ok", challenge=self.challenge_enabled,
                                    policy=self.policy.name, stage=self.stage)
                    continue
                if kind == "reference":
                    error = self.set_reference(message)
                    if error:
                        await self.send(type="error", message=error)
                    else:
                        await self.send(type="reference_ok", count=len(self.references),
                                        challenge=self.challenge_enabled, policy=self.policy.name)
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

                # The action stage runs its own landmark analysis inside check_action.
                preparing = self.stage == STAGE_ANTISPOOF
                frame, fingerprint, preparation_analysis = await run_in_pool(
                    self.state.cpu_pool, inspect_frame, message.get("frame"),
                    self.state.face_analyzer if preparing else None,
                    timeout=self.remaining,
                )
                if frame is None:
                    await self.send(type="error", message="cannot_decode_frame")
                    continue

                # No-face frames skip the replay guard and every model, so an
                # empty or covered camera ends with no_face_timeout.
                if preparing and not preparation_analysis.get("face_found"):
                    await self.stage_antispoof(frame, analysis=preparation_analysis)
                    continue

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
                    self.stage_antispoof(frame, analysis=preparation_analysis) if preparing
                    else self.stage_action(frame)
                )
                if done:
                    return

            await self.deadline_failure()
        except asyncio.TimeoutError:
            await self.deadline_failure()

    # -- stage 1: anti-spoof on every frame, identity in the background ---

    async def stage_antispoof(self, frame, *, analysis=None) -> bool:
        # Cheap face/pose analysis precedes expensive inference when no face is visible.
        if analysis is None:
            analysis = (await run_in_pool(
                self.state.cpu_pool, self.state.face_analyzer.analyze,
                frame, timeout=self.remaining,
            )).to_dict()
        now = self.loop.time()
        if not self.observe_face(analysis):
            self.neutral_since = None
            self.neutral_yaws.clear()
            self.face_matches = 0
            await self.send(type="ack", face_found=False, face_verified=self.identity_verified,
                            preparation_remaining_seconds=(
                                settings.preparation_seconds if self.challenge_enabled else 0.0),
                            no_face_remaining_seconds=round(self.remaining, 2),
                            challenge=self.challenge_enabled, policy=self.policy.name)
            return False

        preparation_remaining = 0.0
        if self.challenge_enabled:
            if self.is_neutral(analysis):
                if self.neutral_since is None:
                    self.neutral_since = now
                self.neutral_yaws.append(float(analysis.get("yaw", 0.0)))
                self.neutral_yaw = sum(self.neutral_yaws) / len(self.neutral_yaws)
            else:
                self.neutral_since = None
                self.neutral_yaws.clear()
            preparation_remaining = (
                settings.preparation_seconds if self.neutral_since is None else
                max(0.0, settings.preparation_seconds - now + self.neutral_since))

        try:
            self._consume_identity()
            started = False
            if not self.identity_verified and self.identity_task is None:
                self._start_identity(frame)
                started = True

            live = await self.check_liveness(frame)
            if started:
                self.identity_frame_real = bool(live["is_real"])

            decision = self.liveness.add(
                is_real=live["is_real"], score=live["score"],
                reason=live["reason"], frame_index=self.frame_index,
            )
            liveness_ok = bool(decision.get("ready") and decision.get("ok"))
            # Never wait for the recogniser here: the ack stays fast and the
            # verdict is folded in on the frame after the check completes.
            self._consume_identity()
        except asyncio.TimeoutError:
            raise
        except _IdentityError as exc:
            print(f"[session] identity check failed: {exc}")
            await self.fail("face_recognition", "identity_error")
            return True
        except Exception as exc:
            print(f"[session] liveness check failed: {exc}")
            await self.fail("antispoof", "liveness_error")
            return True

        await self.send(
            type="ack", frame_index=self.frame_index, face_found=True,
            preparation_remaining_seconds=round(preparation_remaining, 2),
            is_real=live["is_real"], score=live["score"], reason=live["reason"],
            face_matches=self.face_matches, face_verified=self.identity_verified,
            identity={"checked": started, **self.identity_diagnostics()},
            identity_pending=self.identity_task is not None,
            identity_checks=self.identity_checks,
            challenge=self.challenge_enabled, policy=self.policy.name,
            decision=decision, remaining_seconds=round(self.remaining, 2),
        )

        if decision.get("reason") == "screen_replay_detected":
            await self.fail("antispoof", "screen_replay_detected", decision=decision)
            return True

        if not self.challenge_enabled:
            return await self.finish_without_challenge(decision, liveness_ok)

        if preparation_remaining <= 0:
            # Finish initial guidance by wall clock, not by inference frame count.
            # Keep collecting liveness during the single random challenge.
            self.stage = STAGE_ACTION
            self.challenge.neutral_count = self.challenge.neutral_frames
            await self.send(type="liveness_passed", ok=True, next_stage=STAGE_ACTION,
                            action=self.action, neutral_ready=True, step=1,
                            total_steps=settings.challenge_steps,
                            liveness_complete=bool(decision.get("ok")))

        return False

    async def finish_without_challenge(self, decision: dict, liveness_ok: bool) -> bool:
        """Eased policy: done once the liveness window and identity both hold."""
        if not liveness_ok:
            return False
        summary = {k: decision.get(k) for k in ("real_count", "fake_count", "real_ratio", "avg_score")}
        if self.identity_verified:
            self.passed("antispoof", "liveness_passed", **summary)
            await self.final(True, "verification_complete")
            return True
        if self.identity_checks >= settings.identity_max_checks:
            self.passed("antispoof", "liveness_passed", **summary)
            await self.fail("face_recognition", "face_not_matched",
                            matches=self.face_matches, identity=self.identity_diagnostics())
            return True
        # Liveness holds; keep the window sliding while identity evidence arrives.
        return False

    # -- challenge: anti-spoof, action and (when due) identity on the SAME frame

    async def stage_action(self, frame) -> bool:
        try:
            # A preparation-stage check may still be finishing; use it if done.
            self._consume_identity()
            periodic = self.frame_index % settings.identity_check_interval == 0
            # Identity is mandatory on the frame that can complete the action and
            # on periodic frames once verified; until verified, every trusted frame
            # contributes unless a preparation check is still in flight. All of it
            # runs in the same gather as anti-spoof and MediaPipe, not after them.
            required = self.challenge.may_complete() or (self.identity_verified and periodic)
            with_identity = required or (not self.identity_verified and self.identity_task is None)
            checks = [
                self.check_liveness(frame),
                run_in_pool(
                    self.state.cpu_pool, self.state.face_analyzer.check_action,
                    frame, self.action, timeout=self.remaining,
                ),
            ]
            if with_identity:
                checks.append(self.check_identity(frame))
            results = await gather_checks(*checks)
            live, result = results[0], results[1]
            identity = results[2] if with_identity else None

            decision = self.liveness.add(
                is_real=live["is_real"], score=live["score"],
                reason=live["reason"], frame_index=self.frame_index,
            )
            if decision.get("reason") == "screen_replay_detected":
                await self.fail("antispoof", "screen_replay_detected", decision=decision)
                return True

            analysis = result.get("analysis") or {}
            self.observe_face(analysis)
            # Anatomical left is positive yaw for unmirrored MediaPipe input.
            # Compare with the neutral pose to tolerate camera mounting offsets.
            if self.action in ("turn_left", "turn_right") and analysis.get("pose_valid", True):
                delta = float(analysis.get("yaw", 0.0)) - self.neutral_yaw
                threshold = getattr(self.state.face_analyzer, "yaw_threshold", 15.0)
                if "yaw" in analysis:
                    result["ok"] = delta >= threshold if self.action == "turn_left" else delta <= -threshold
                    analysis["relative_yaw"] = round(delta, 2)
            trusted = bool(live["is_real"] and live["score"] >= self.policy.min_avg_score)
            model_fake = not live["is_real"] and live["reason"].startswith("label=")
            self.spoof_streak = self.spoof_streak + 1 if model_fake else 0
            if self.spoof_streak >= settings.max_consecutive_spoof_frames:
                await self.fail("antispoof", "spoof_detected")
                return True

            neutral = self.is_neutral(analysis)
            progress = self.challenge.observe(
                detected=bool(result["ok"]), face_found=bool(analysis.get("face_found")),
                neutral=neutral, trusted=trusted, now=self.loop.time(),
            )
            self.action_matches = progress.matches
            wants_identity = trusted and (
                not self.identity_verified or progress.step_complete or periodic)
            if wants_identity and not with_identity and (
                    progress.step_complete or self.identity_verified):
                # Safety net: the prediction above covers these frames.
                identity = await self.check_identity(frame)
                with_identity = True
            # Otherwise an unverified frame is skipped while a preparation check
            # is still in flight; that check's verdict lands on the next frame.
            if wants_identity and with_identity:
                self.record_identity(identity)
                if identity and identity["verified"]:
                    self.face_matches += 1
                    if self.face_matches >= self.policy.face_matches_required:
                        self.identity_verified = True
                        self.passed("face_recognition", "face_matched", matches=self.face_matches)
                else:
                    self.face_matches = 0
                    was_verified = self.identity_verified
                    self.identity_verified = False
                    if was_verified or progress.step_complete:
                        await self.fail("face_recognition",
                                        "identity_mismatch" if was_verified else "face_not_matched",
                                        identity=self.identity_diagnostics())
                        return True

            completed = progress.step_complete and (
                not progress.sequence_complete or (bool(decision.get("ok")) and self.identity_verified)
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
                face_verified=self.identity_verified, identity=self.identity_diagnostics(),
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
        except Exception as exc:
            print(f"[session] challenge analysis failed: {exc}")
            await self.fail("antispoof", "challenge_analysis_error")
            return True
