"""Rotation math tests without loading MediaPipe or camera models."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy required for rotation tests")
class HeadPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "_head_pose_tests", Path(__file__).parents[1] / "src/face_actions.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module,
                "cv2": SimpleNamespace(), "mediapipe": SimpleNamespace()}):
            spec.loader.exec_module(module)
        cls.analyzer = module.FaceActionAnalyzer

    def pose(self, matrix):
        return self.analyzer._head_pose(SimpleNamespace(
            facial_transformation_matrixes=[matrix]))

    def test_neutral_rotation(self):
        np.testing.assert_allclose(self.pose(np.eye(4)), [0, 0, 0], atol=1e-8)

    def test_scaled_left_and_right_rotations(self):
        for degrees in (-30, -18, 18, 30):
            angle = np.radians(degrees)
            rotation = np.array([[np.cos(angle), 0, np.sin(angle)],
                                 [0, 1, 0],
                                 [-np.sin(angle), 0, np.cos(angle)]])
            matrix = np.eye(4)
            matrix[:3, :3] = rotation @ np.diag([1.1, 0.9, 1.2])
            pitch, yaw, roll = self.pose(matrix)
            self.assertAlmostEqual(yaw, degrees, places=6)
            self.assertAlmostEqual(pitch, 0, places=6)
            self.assertAlmostEqual(roll, 0, places=6)

    def test_invalid_rotation_is_rejected(self):
        for matrix in (np.zeros((4, 4)), np.full((4, 4), np.nan), np.zeros(3)):
            with self.assertRaises(ValueError):
                self.pose(matrix)
