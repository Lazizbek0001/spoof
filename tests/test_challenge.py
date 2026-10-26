import unittest

from src.challenge import ChallengeSequence, ReplayGuard
from src.liveness import LivenessSession


class ChallengeTests(unittest.TestCase):
    def make(self, **kwargs):
        return ChallengeSequence(steps=2, neutral_frames=2, action_frames=2,
                                 min_action_seconds=0.2,
                                 actions=["smile", "turn_left"], **kwargs)

    def observe(self, policy, *, detected=False, neutral=False, trusted=True,
                face_found=True, now=0.0):
        return policy.observe(detected=detected, neutral=neutral, trusted=trusted,
                              face_found=face_found, now=now)

    def test_already_performing_action_does_not_count(self):
        policy = self.make()
        for i in range(10):
            result = self.observe(policy, detected=True, now=i)
            self.assertFalse(result.step_complete)
            self.assertEqual(result.matches, 0)

    def test_neutral_action_duration_and_next_prompt(self):
        policy = self.make()
        self.observe(policy, neutral=True)
        self.assertTrue(self.observe(policy, neutral=True).neutral_ready)
        self.assertFalse(self.observe(policy, detected=True, now=1).step_complete)
        self.assertFalse(self.observe(policy, detected=True, now=1.1).step_complete)
        result = self.observe(policy, detected=True, now=1.3)
        self.assertTrue(result.step_complete)
        self.assertFalse(result.sequence_complete)
        policy.advance()
        self.assertEqual(policy.action, "turn_left")
        self.assertEqual(policy.matches, 0)
        self.assertFalse(self.observe(policy, detected=True).step_complete)

    def test_untrusted_or_missing_face_requires_new_neutral(self):
        for bad in ({"trusted": False}, {"face_found": False}):
            policy = self.make()
            self.observe(policy, neutral=True)
            self.observe(policy, neutral=True)
            self.observe(policy, detected=True, now=1)
            self.observe(policy, detected=True, **bad)
            self.assertFalse(self.observe(policy, detected=True, now=2).neutral_ready)

    def test_random_sequence_has_no_adjacent_duplicate(self):
        policy = ChallengeSequence(steps=100)
        for _ in range(99):
            previous = policy.action
            policy.advance()
            self.assertNotEqual(previous, policy.action)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            ChallengeSequence(steps=0)


class ReplayTests(unittest.TestCase):
    def test_static_image_rejected_after_repeats(self):
        guard = ReplayGuard()
        self.assertEqual(guard.observe(b"a"), (False, False))
        self.assertEqual(guard.observe(b"a"), (True, False))
        guard.observe(b"a")
        self.assertEqual(guard.observe(b"a"), (True, True))

    def test_looped_sequence_and_new_frame(self):
        guard = ReplayGuard()
        for key in (b"a", b"b", b"c"):
            self.assertEqual(guard.observe(key), (False, False))
        for key in (b"a", b"b"):
            self.assertEqual(guard.observe(key), (True, False))
        self.assertEqual(guard.observe(b"c"), (True, True))
        self.assertEqual(guard.observe(b"d"), (False, False))

    def test_history_is_bounded_and_counts_evicted(self):
        guard = ReplayGuard(history_size=3)
        for i in range(1000):
            guard.observe(str(i).encode())
        self.assertEqual(len(guard._history), 3)
        self.assertEqual(len(guard._seen), 3)
        self.assertEqual(guard.observe(b"0"), (False, False))

    def test_repeated_keys_evicted_without_losing_recent_copy(self):
        guard = ReplayGuard(history_size=2)
        guard.observe(b"a")
        guard.observe(b"a")
        guard.observe(b"b")
        self.assertTrue(guard.observe(b"a")[0])


class LivenessTests(unittest.TestCase):
    def test_screen_rejection_survives_window_eviction(self):
        live = LivenessSession(window_size=3, min_real_frames=3)
        live.add(is_real=False, score=0.1, reason="screen_banding", frame_index=0)
        for i in range(10):
            result = live.add(is_real=True, score=0.99, reason="ok", frame_index=i+1)
        self.assertEqual(result["reason"], "screen_replay_detected")
        self.assertFalse(result["ok"])

    def test_full_real_window_required(self):
        live = LivenessSession(window_size=3, min_real_frames=3)
        for i in range(2):
            self.assertFalse(live.add(is_real=True, score=0.99, reason="ok", frame_index=i)["ok"])
        self.assertTrue(live.add(is_real=True, score=0.99, reason="ok", frame_index=2)["ok"])
