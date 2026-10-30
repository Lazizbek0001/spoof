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

CONFIG = SimpleNamespace(
    max_connection_seconds=60, window_size=3, min_real_frames=3,
    min_avg_score=0.9, required_real_ratio=0.8, face_matches_required=2,
    action_matches_required=2, neutral_frames_required=2, min_action_seconds=0,
    challenge_steps=2, identity_check_interval=5, max_consecutive_spoof_frames=3,
    max_frame_fps=10,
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

        async def analyze(frame):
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

        async def analyze(frame):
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
