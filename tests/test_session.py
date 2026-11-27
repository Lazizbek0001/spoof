"""Orchestration tests with explicit inference doubles, no vision dependencies."""
import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.challenge import ChallengeSequence

STRICT = SimpleNamespace(
    name="strict", window_size=3, min_real_frames=3, min_avg_score=0.9,
    required_real_ratio=0.8, face_matches_required=2, face_distance_threshold=None,
)
EASED = SimpleNamespace(
    name="eased", window_size=2, min_real_frames=2, min_avg_score=0.8,
    required_real_ratio=0.7, face_matches_required=1, face_distance_threshold=0.35,
)
CONFIG = SimpleNamespace(
    max_connection_seconds=60, strict=STRICT, eased=EASED,
    policy_for=lambda challenge: STRICT if challenge else EASED,
    action_matches_required=2, neutral_frames_required=2, min_action_seconds=0,
    challenge_steps=2, identity_check_interval=5, max_consecutive_spoof_frames=3,
    max_frame_fps=10, challenge_default=True, challenge_client_choice=True,
    identity_max_checks=4, preparation_seconds=3, no_face_seconds=5,
)


async def fake_run_in_pool(pool, func, *args, timeout):
    return func(*args)


def load_session():
    helpers = types.ModuleType("src.helpers")
    helpers.run_in_pool = fake_run_in_pool
    helpers.antispoof = None
    helpers.decode_frame = None
    helpers.receive_message = None
    modules = {
        "numpy": SimpleNamespace(ndarray=object),
        "fastapi": SimpleNamespace(WebSocket=object),
        "src.config": SimpleNamespace(settings=CONFIG),
        "src.helpers": helpers,
        "src.frame_security": SimpleNamespace(frame_fingerprint=lambda frame: frame),
        "src.executors": SimpleNamespace(CapacityError=type("CapacityError", (RuntimeError,), {})),
    }
    spec = importlib.util.spec_from_file_location(
        "_session_test_target", Path(__file__).parents[1] / "src/session.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


TARGET = load_session()
Session = TARGET.Session


class Socket:
    def __init__(self):
        self.messages = []
        self.app = SimpleNamespace(state=SimpleNamespace(
            cpu_pool=None, recog_pool=None, face_analyzer=SimpleNamespace()
        ))

    async def send_json(self, message):
        self.messages.append(message)


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_identity_distances_are_reported_without_changing_decision(self):
        self.session.identity_verified = False
        self.session.stage = "antispoof"

        async def mismatch(frame):
            return {"verified": False, "distance": 0.72,
                    "similarity": 0.28, "threshold": 0.40}

        self.session.check_identity = mismatch
        self.session.neutral_since = self.session.loop.time() - 3
        for index in range(1, 4):
            await asyncio.sleep(0)  # background identity settles between frames
            self.session.frame_index = index
            done = await self.session.stage_antispoof(object())
        self.assertFalse(done)
        self.assertEqual(self.session.stage, "action")
        self.result["ok"] = True
        self.session.challenge.neutral_count = 2
        await self.session.stage_action(object())
        await self.session.stage_action(object())
        final = self.finals()[-1]
        self.assertFalse(final["ok"])
        self.assertEqual(final["reason"], "face_not_matched")
        diagnostics = final["decision"]["identity"]
        self.assertEqual(diagnostics["distance"], 0.72)
        self.assertEqual(diagnostics["best_distance"], 0.72)
        self.assertEqual(diagnostics["threshold"], 0.40)
        self.assertGreaterEqual(diagnostics["checks"], 3)
        self.assertTrue(diagnostics["face_found"])
        acks = [message for message in self.ws.messages if message["type"] == "ack"]
        self.assertEqual(acks[-1]["identity"]["distance"], 0.72)
        self.assertEqual(self.session.face_matches, 0)

    async def test_identity_no_face_is_distinguished_from_a_distance_mismatch(self):
        self.session.record_identity(None)
        info = self.session.identity_diagnostics()
        self.assertFalse(info["face_found"])
        self.assertIsNone(info["distance"])

    async def test_wrong_reference_model_is_rejected(self):
        self.ws.app.state.recognizer = SimpleNamespace(MODEL="buffalo_l")
        error = self.session.set_reference({
            "model_name": "Facenet512", "embedding": [0.1] * 512,
        })
        self.assertEqual(error, "reference_model_mismatch")

    async def asyncSetUp(self):
        self.ws = Socket()
        self.session = Session(self.ws)
        self.session.stage = "action"
        self.session.identity_verified = True
        self.session.references = ["reference"]
        self.session.challenge = ChallengeSequence(
            steps=2, neutral_frames=2, action_frames=2,
            min_action_seconds=0, actions=["smile", "turn_left"],
        )
        self.session.action = self.session.challenge.action
        self.live = {"is_real": True, "score": 0.99, "reason": "label=1"}
        self.result = {
            "ok": False, "reason": "action_not_detected",
            "analysis": {"face_found": True, "head_direction": "center",
                         "left_eye_closed": False, "right_eye_closed": False, "smiling": False},
        }
        self.identity_ok = True
        self.identity_calls = 0

        async def live(frame):
            return self.live

        async def identity(frame):
            self.identity_calls += 1
            return {"verified": self.identity_ok}

        self.session.check_liveness = live
        self.session.check_identity = identity
        self.ws.app.state.face_analyzer.check_action = lambda frame, action: self.result
        self.ws.app.state.face_analyzer.analyze = lambda frame: SimpleNamespace(to_dict=lambda: self.result["analysis"])

    async def tick(self, *, action=False, real=True):
        self.session.frame_index += 1
        self.result["ok"] = action
        self.result["analysis"]["smiling"] = action
        self.live = {"is_real": real, "score": 0.99 if real else 0.1,
                     "reason": "label=1" if real else "label=0"}
        return await self.session.stage_action(object())

    def finals(self):
        return [m for m in self.ws.messages if m["type"] == "final"]

    async def first_step(self):
        for action in (False, False, True, True):
            self.assertFalse(await self.tick(action=action))

    async def test_spoof_during_challenge_never_passes(self):
        for _ in range(2):
            self.assertFalse(await self.tick())
        for _ in range(2):
            self.assertFalse(await self.tick(action=True, real=False))
        self.assertTrue(await self.tick(action=True, real=False))
        self.assertFalse(self.finals()[-1]["ok"])
        self.assertEqual(self.finals()[-1]["reason"], "spoof_detected")

    async def test_sequence_success_checks_identity_and_liveness(self):
        await self.first_step()
        self.assertEqual(self.session.action, "turn_left")
        self.assertEqual(self.ws.messages[-1]["type"], "challenge_next")
        for action in (False, False, True):
            self.assertFalse(await self.tick(action=action))
        self.assertTrue(await self.tick(action=True))
        self.assertTrue(self.finals()[-1]["ok"])
        self.assertGreaterEqual(self.identity_calls, 2)
        self.assertEqual(len(self.session.challenge.completed), 2)

    async def test_identity_swap_fails_on_step_completion(self):
        await self.tick()
        await self.tick()
        await self.tick(action=True)
        self.identity_ok = False
        self.assertTrue(await self.tick(action=True))
        self.assertEqual(self.finals()[-1]["reason"], "identity_mismatch")
        self.assertFalse(self.finals()[-1]["decision"]["face_verified"])

    async def test_screen_replay_during_action_hard_rejected(self):
        self.live = {"is_real": False, "score": 0.1, "reason": "screen_banding"}
        self.assertTrue(await self.session.stage_action(object()))
        self.assertEqual(self.finals()[-1]["reason"], "screen_replay_detected")

    async def test_inference_exception_fails_closed(self):
        async def broken(frame):
            raise RuntimeError("internal model failure")
        self.session.check_liveness = broken
        self.assertTrue(await self.session.stage_action(object()))
        self.assertFalse(self.finals()[-1]["ok"])
        self.assertNotIn("internal model failure", str(self.finals()))

    async def test_final_step_waits_for_fresh_liveness_window(self):
        from src.liveness import LivenessSession
        await self.first_step()
        self.session.liveness = LivenessSession(window_size=8, min_real_frames=8)
        for action in (False, False, True, True, True, True, True):
            self.assertFalse(await self.tick(action=action))
        self.assertTrue(await self.tick(action=True))
        self.assertTrue(self.finals()[-1]["ok"])

    async def test_action_and_antispoof_are_started_concurrently(self):
        action_started = asyncio.Event()

        def action(frame, prompt):
            action_started.set()
            return self.result

        async def live(frame):
            await asyncio.wait_for(action_started.wait(), 0.2)
            return self.live

        self.ws.app.state.face_analyzer.check_action = action
        self.session.check_liveness = live
        self.assertFalse(await self.session.stage_action(object()))
        self.assertTrue(action_started.is_set())

    async def test_reset_preserves_replay_history(self):
        self.session.replay_guard.observe(b"old")
        self.session.reset()
        self.assertTrue(self.session.replay_guard.observe(b"old")[0])

    async def test_duplicate_frames_do_not_reach_models(self):
        messages = iter([
            {"type": "frame", "frame": b"same"} for _ in range(4)
        ])
        calls = []

        async def receive(ws, remaining):
            self.session.last_frame_at = float("-inf")
            return next(messages)

        async def analyze(frame, **kwargs):
            calls.append(frame)
            return False

        self.session.stage_antispoof = analyze
        with patch.object(TARGET, "receive_message", receive), \
             patch.object(TARGET, "decode_frame", lambda frame: frame), \
             patch.object(CONFIG, "max_frame_fps", 1e12):
            await self.session.run()
        self.assertEqual(calls, [b"same"])
        self.assertEqual(self.finals()[-1]["reason"], "repeated_frames_detected")

    async def test_reset_cannot_erase_duplicate_history(self):
        messages = iter([
            {"type": "frame", "frame": b"same"},
            {"type": "reset"},
            {"type": "frame", "frame": b"same"},
            {"type": "frame", "frame": b"same"},
            {"type": "frame", "frame": b"same"},
        ])

        async def receive(ws, remaining):
            self.session.last_frame_at = float("-inf")
            return next(messages)

        async def analyze(frame, **kwargs):
            return False

        self.session.stage_antispoof = analyze
        with patch.object(TARGET, "receive_message", receive), \
             patch.object(TARGET, "decode_frame", lambda frame: frame), \
             patch.object(CONFIG, "max_frame_fps", 1e12):
            await self.session.run()
        self.assertEqual(self.finals()[-1]["reason"], "repeated_frames_detected")

    async def test_timeout_is_propagated_to_connection_deadline_handler(self):
        async def timeout(frame):
            raise asyncio.TimeoutError()
        self.session.check_liveness = timeout
        with self.assertRaises(asyncio.TimeoutError):
            await self.session.stage_action(object())

    async def test_step_completion_identity_runs_concurrently_with_action(self):
        order = []

        def action(frame, prompt):
            order.append("action")
            return self.result

        async def identity(frame):
            order.append("identity")
            self.identity_calls += 1
            return {"verified": True}

        self.ws.app.state.face_analyzer.check_action = action
        self.session.check_identity = identity
        await self.tick()
        await self.tick()
        await self.tick(action=True)
        self.assertEqual(self.identity_calls, 0)
        order.clear()
        self.assertFalse(await self.tick(action=True))
        # Both ran inside one gather for the completing frame.
        self.assertEqual(sorted(order), ["action", "identity"])
        self.assertEqual(self.identity_calls, 1)


class AntispoofStageTests(unittest.IsolatedAsyncioTestCase):
    """Stage 1 with inference doubles: background identity and the skip option."""

    async def asyncSetUp(self):
        self.ws = Socket()
        self.session = Session(self.ws)
        self.session.references = ["reference"]
        self.live = {"is_real": True, "score": 0.99, "reason": "label=1"}
        self.identity_ok = True
        self.identity_calls = 0
        self.identity_gate = None

        async def live(frame):
            return self.live

        async def identity(frame):
            self.identity_calls += 1
            if self.identity_gate is not None:
                await self.identity_gate.wait()
            return {"verified": self.identity_ok, "distance": 0.1}

        self.session.check_liveness = live
        self.session.check_identity = identity
        self.analysis = {"face_found": True, "head_direction": "center", "yaw": 0.0,
                         "left_eye_closed": False, "right_eye_closed": False, "smiling": False}
        self.ws.app.state.face_analyzer.analyze = (
            lambda frame: SimpleNamespace(to_dict=lambda: dict(self.analysis)))

    async def tick(self, *, real=True):
        # Between frames the server suspends in receive_message, which is when
        # a finished background check gets to settle; model that turn here.
        await asyncio.sleep(0)
        self.session.frame_index += 1
        self.live = {"is_real": real, "score": 0.99 if real else 0.1,
                     "reason": "label=1" if real else "label=0"}
        return await self.session.stage_antispoof(object())

    def finals(self):
        return [m for m in self.ws.messages if m["type"] == "final"]

    def acks(self):
        return [m for m in self.ws.messages if m["type"] == "ack"]

    async def test_challenge_mode_moves_to_action_stage_with_strict_policy(self):
        self.assertEqual(self.session.policy.name, "strict")
        self.assertIsNotNone(self.session.action)
        self.assertFalse(await self.tick())
        self.assertEqual(self.session.stage, "antispoof")
        self.assertEqual(self.acks()[-1]["preparation_remaining_seconds"], 3)
        self.session.neutral_since = self.session.loop.time() - 3
        self.assertFalse(await self.tick())
        self.assertEqual(self.session.stage, "action")
        self.assertEqual(self.ws.messages[-1]["type"], "liveness_passed")
        self.assertEqual(self.ws.messages[-1]["action"], self.session.action)
        self.assertEqual(self.finals(), [])

    async def test_skipped_challenge_ignores_neutral_preparation(self):
        self.session.set_challenge(False)
        self.analysis["smiling"] = True  # not neutral: irrelevant without a challenge
        self.assertFalse(await self.tick())
        self.assertEqual(self.acks()[-1]["preparation_remaining_seconds"], 0)
        self.assertTrue(await self.tick())
        self.assertTrue(self.finals()[-1]["ok"])
        self.assertNotIn("liveness_passed", [m["type"] for m in self.ws.messages])

    async def test_skipped_challenge_still_times_out_without_a_face(self):
        self.session.set_challenge(False)
        self.analysis["face_found"] = False
        self.assertFalse(await self.tick())
        self.assertFalse(self.acks()[-1]["face_found"])
        self.assertEqual(self.identity_calls, 0)

    async def test_skipped_challenge_finishes_with_eased_policy(self):
        self.assertIsNone(self.session.set_challenge(False))
        self.assertEqual(self.session.policy.name, "eased")
        self.assertIsNone(self.session.action)
        self.assertFalse(await self.tick())
        self.assertTrue(await self.tick())
        final = self.finals()[-1]
        self.assertTrue(final["ok"])
        self.assertEqual(final["reason"], "verification_complete")
        self.assertFalse(final["decision"]["challenge"])
        self.assertEqual(final["decision"]["policy"], "eased")
        self.assertTrue(final["decision"]["liveness"])
        self.assertTrue(final["decision"]["face_verified"])

    async def test_eased_distance_threshold_reaches_recogniser(self):
        seen = []

        async def run_in_pool(pool, func, *args, timeout):
            seen.append(args)
            return {"verified": True, "distance": 0.2}

        self.session.set_challenge(False)
        self.session.check_identity = Session.check_identity.__get__(self.session)
        self.ws.app.state.recognizer = SimpleNamespace(verify=lambda *a: None)
        with patch.object(TARGET, "run_in_pool", run_in_pool):
            await self.session.check_identity(object())
        self.assertEqual(seen[0][2], 0.35)

    async def test_identity_never_blocks_the_ack(self):
        self.session.set_challenge(False)
        self.identity_gate = asyncio.Event()
        self.assertFalse(await self.tick())
        # Liveness is ready on this frame but identity is not: keep collecting,
        # with the ack still returned immediately.
        self.assertFalse(await self.tick())
        self.assertEqual(len(self.acks()), 2)
        self.assertTrue(self.acks()[-1]["decision"]["ok"])
        self.assertTrue(self.acks()[-1]["identity_pending"])
        self.assertEqual(self.identity_calls, 1)  # one check in flight at a time
        self.assertEqual(self.finals(), [])
        self.identity_gate.set()
        self.assertTrue(await self.tick())
        self.assertTrue(self.session.identity_verified)
        self.assertTrue(self.finals()[-1]["ok"])

    async def test_challenge_stage_uses_finished_preparation_check(self):
        self.identity_gate = asyncio.Event()
        self.assertFalse(await self.tick())  # check started, still pending
        self.session.neutral_since = self.session.loop.time() - 3
        self.assertFalse(await self.tick())
        self.assertEqual(self.session.stage, "action")
        self.assertIsNotNone(self.session.identity_task)
        self.identity_gate.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        result = {"ok": False, "reason": "action_not_detected", "analysis": dict(self.analysis)}
        self.ws.app.state.face_analyzer.check_action = lambda frame, action: result
        self.session.frame_index += 1
        self.assertFalse(await self.session.stage_action(object()))
        self.assertIsNone(self.session.identity_task)
        self.assertGreaterEqual(self.session.identity_checks, 1)

    async def test_photo_frames_cannot_supply_identity_matches(self):
        self.session.set_challenge(False)
        for _ in range(3):
            self.assertFalse(await self.tick(real=False))
        self.assertEqual(self.session.face_matches, 0)
        self.assertFalse(self.session.identity_verified)

    async def test_wrong_person_fails_after_max_identity_checks(self):
        self.identity_ok = False
        self.session.set_challenge(False)
        done = False
        for _ in range(10):
            done = await self.tick()
            if done:
                break
        self.assertTrue(done)
        final = self.finals()[-1]
        self.assertEqual(final["reason"], "face_not_matched")
        self.assertTrue(final["decision"]["liveness"])
        self.assertFalse(final["decision"]["face_verified"])
        self.assertGreaterEqual(self.identity_calls, CONFIG.identity_max_checks)

    async def test_identity_failure_is_not_leaked(self):
        async def broken(frame):
            raise RuntimeError("internal recogniser failure")
        self.session.check_identity = broken
        self.assertFalse(await self.tick())
        self.assertTrue(await self.tick())
        self.assertEqual(self.finals()[-1]["reason"], "identity_error")
        self.assertNotIn("internal recogniser failure", str(self.ws.messages))

    async def test_recogniser_capacity_errors_are_retried(self):
        calls = []

        async def busy(frame):
            calls.append(frame)
            if len(calls) == 1:
                raise TARGET.CapacityError("busy")
            return {"verified": True, "distance": 0.1}

        self.session.set_challenge(False)
        self.session.check_identity = busy
        self.assertFalse(await self.tick())
        # The busy result is dropped without counting as a check and a fresh
        # check starts for this frame; its verdict lands on the next one.
        self.assertFalse(await self.tick())
        self.assertEqual(self.acks()[-1]["identity_checks"], 0)
        self.assertTrue(await self.tick())
        self.assertEqual(len(calls), 2)
        self.assertTrue(self.finals()[-1]["ok"])

    async def test_switching_mode_resets_evidence_and_can_be_locked(self):
        self.assertFalse(await self.tick())
        self.assertEqual(self.session.frame_index, 1)
        self.assertIsNone(self.session.set_challenge(False))
        self.assertEqual(self.session.frame_index, 0)
        self.assertIsNone(self.session.identity_task)
        self.assertEqual(self.session.set_challenge("no"), "challenge_must_be_boolean")
        with patch.object(CONFIG, "challenge_client_choice", False):
            self.assertEqual(self.session.set_challenge(True), "challenge_option_locked")
            self.assertIsNone(self.session.set_challenge(False))  # unchanged is fine
        self.assertFalse(self.session.challenge_enabled)

    async def test_options_message_switches_mode_over_the_wire(self):
        messages = iter([
            {"type": "options", "challenge": False},
            {"type": "frame", "frame": b"f1", "challenge": True},
            {"type": "close"},
        ])

        async def receive(ws, remaining):
            self.session.last_frame_at = float("-inf")
            return next(messages)

        async def analyze(frame, **kwargs):
            return False

        self.session.stage_antispoof = analyze
        with patch.object(TARGET, "receive_message", receive), \
             patch.object(TARGET, "decode_frame", lambda frame: frame):
            await self.session.run()
        options = [m for m in self.ws.messages if m["type"] == "options_ok"]
        self.assertEqual(options[0]["challenge"], False)
        self.assertEqual(options[0]["policy"], "eased")
        self.assertTrue(self.session.challenge_enabled)
        self.assertEqual(self.session.policy.name, "strict")

    async def test_run_cancels_pending_identity_on_exit(self):
        self.identity_gate = asyncio.Event()
        messages = iter([{"type": "frame", "frame": b"f1"}, {"type": "close"}])

        async def receive(ws, remaining):
            self.session.last_frame_at = float("-inf")
            return next(messages)

        with patch.object(TARGET, "receive_message", receive), \
             patch.object(TARGET, "decode_frame", lambda frame: frame):
            await self.session.run()
        self.assertIsNone(self.session.identity_task)

class TimingTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = SessionTests.asyncSetUp
    tick = SessionTests.tick
    finals = SessionTests.finals
    async def test_preparation_advances_after_three_seconds_without_full_window(self):
        self.session.stage = "antispoof"
        self.session.neutral_since = self.session.loop.time() - 2.9
        self.assertFalse(await self.session.stage_antispoof(object()))
        self.assertEqual(self.session.stage, "antispoof")
        self.session.neutral_since = self.session.loop.time() - 3.0
        self.assertFalse(await self.session.stage_antispoof(object()))
        self.assertEqual(self.session.stage, "action")
        self.assertTrue(self.ws.messages[-1]["neutral_ready"])
        self.assertFalse(self.ws.messages[-1]["liveness_complete"])

    async def test_non_neutral_pose_restarts_preparation(self):
        self.session.neutral_since = self.session.loop.time() - 3
        self.result["analysis"]["smiling"] = True
        await self.session.stage_antispoof(object())
        self.assertIsNone(self.session.neutral_since)
        self.assertNotEqual(self.ws.messages[-1]["type"], "liveness_passed")

    async def test_missing_face_skips_expensive_models(self):
        self.result["analysis"]["face_found"] = False
        async def forbidden(frame):
            raise AssertionError("No face should skip inference")
        self.session.check_liveness = forbidden
        self.session.check_identity = forbidden
        await self.session.stage_antispoof(object())
        self.assertFalse(self.ws.messages[-1]["face_found"])

    async def test_no_frames_ends_after_face_deadline(self):
        self.session.face_deadline = self.session.loop.time() + 0.02
        async def silent(ws, remaining):
            await asyncio.sleep(remaining)
            raise asyncio.TimeoutError
        with patch.object(TARGET, "receive_message", silent):
            await self.session.run()
        self.assertEqual(self.finals()[-1]["reason"], "no_face_timeout")

    async def test_one_challenge_finishes_only_with_liveness_and_identity(self):
        self.session.challenge = ChallengeSequence(steps=1, neutral_frames=2,
            action_frames=2, min_action_seconds=0, actions=["smile"])
        for action in (False, False, True):
            self.assertFalse(await self.tick(action=action))
        self.assertTrue(await self.tick(action=True))
        self.assertTrue(self.finals()[-1]["ok"])
        self.assertEqual(len(self.session.challenge.completed), 1)

    async def test_turn_uses_neutral_baseline_and_anatomical_direction(self):
        self.session.action = "turn_left"
        self.session.neutral_yaw = 8
        self.result["analysis"]["yaw"] = 25
        self.result["analysis"]["pose_valid"] = True
        self.result["ok"] = False
        await self.session.stage_action(object())
        event = self.ws.messages[-1]
        self.assertTrue(event["detected"])
        self.result["analysis"]["yaw"] = -25
        await self.session.stage_action(object())
        self.assertFalse(self.ws.messages[-1]["detected"])

    async def test_repeated_empty_frames_wait_full_five_seconds(self):
        now = [0.0]
        self.session.loop = SimpleNamespace(time=lambda: now[0])
        self.session.deadline = 60
        self.session.face_deadline = 5
        self.session.stage = "antispoof"
        self.session.session_id = "default"
        self.result["analysis"]["face_found"] = False
        async def receive(ws, remaining):
            now[0] += 1
            return {"type": "frame", "frame": b"blank"}
        with patch.object(TARGET, "receive_message", receive), \
             patch.object(TARGET, "decode_frame", lambda frame: frame):
            await self.session.run()
        self.assertEqual(now[0], 5)
        self.assertEqual(self.finals()[-1]["reason"], "no_face_timeout")
        self.assertEqual(self.identity_calls, 0)

    async def test_face_presence_refreshes_five_second_deadline(self):
        self.session.loop = SimpleNamespace(time=lambda: 10.0)
        self.session.face_deadline = 12
        self.session.observe_face({"face_found": False})
        self.assertEqual(self.session.face_deadline, 12)
        self.session.observe_face({"face_found": True})
        self.assertEqual(self.session.face_deadline, 15)
