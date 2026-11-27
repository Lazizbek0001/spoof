import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

try:
    import numpy as np
    from src.recognition import FaceRecognizer
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


@unittest.skipUnless(HAS_NUMPY, "NumPy is required for recognition adapter tests")
class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.vector = np.zeros(512, np.float32)
        self.vector[0] = 1
        self.frame = np.zeros((80, 80, 3), np.uint8)
        self.app = MagicMock()
        self.app.get.return_value = [types.SimpleNamespace(embedding=self.vector)]
        self.factory = MagicMock(return_value=self.app)
        self.modules = patch.dict(sys.modules, {
            "onnxruntime": types.SimpleNamespace(
                get_available_providers=lambda: ["CPUExecutionProvider"],
                SessionOptions=types.SimpleNamespace,
            ),
            "insightface": types.ModuleType("insightface"),
            "insightface.app": types.SimpleNamespace(FaceAnalysis=self.factory),
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        environment = patch.dict(os.environ, {
            "FACE_ONNX_PROVIDER": "CPUExecutionProvider",
            "FACE_COSINE_DISTANCE_THRESHOLD": "0.40",
        })
        environment.start()
        self.addCleanup(environment.stop)
        self.recognizer = FaceRecognizer()

    def test_same_identity_and_scaled_reference_match(self):
        result = self.recognizer.verify(np.array([self.vector * 3]), self.frame)
        self.assertTrue(result["verified"])
        self.assertEqual(result["distance"], 0)
        self.assertEqual(result["model"], "buffalo_l")

    def test_orthogonal_identity_does_not_match(self):
        other = np.roll(self.vector, 1)
        self.assertFalse(self.recognizer.verify(np.array([other]), self.frame)["verified"])

    def test_closest_reference_wins(self):
        rows = np.array([np.roll(self.vector, 1), self.vector])
        self.assertTrue(self.recognizer.verify(rows, self.frame)["verified"])

    def test_invalid_vectors_fail(self):
        for vector in ([], [1] * 128, [0] * 512, [float("nan")] * 512,
                       [float("inf")] * 512):
            with self.subTest(vector_length=len(vector)), self.assertRaises(ValueError):
                self.recognizer.normalize(vector)

    def test_invalid_references_fail(self):
        for references in ([], self.vector, [[1, 2]], np.zeros((1, 512))):
            with self.assertRaises(ValueError):
                self.recognizer.verify(references, self.frame)

    def test_missing_or_multiple_faces_fail(self):
        face = types.SimpleNamespace(embedding=self.vector)
        for faces in ([], [face, face]):
            self.app.get.return_value = faces
            with self.assertRaisesRegex(ValueError, "exactly_one_face_required"):
                self.recognizer.embed(self.frame)

    def test_model_is_cached_and_only_required_modules_load(self):
        self.recognizer.warmup()
        self.recognizer.embed(self.frame)
        self.recognizer.embed(self.frame)
        self.factory.assert_called_once()
        kwargs = self.factory.call_args.kwargs
        self.assertEqual(kwargs["name"], "buffalo_l")
        self.assertEqual(kwargs["allowed_modules"], ["detection", "recognition"])
        self.assertEqual(kwargs["providers"], ["CPUExecutionProvider"])
        self.app.prepare.assert_called_once_with(ctx_id=-1, det_size=(640, 640), det_thresh=0.5)
        self.assertIs(self.app.get.call_args.args[0], self.frame)

    def test_model_load_failure_is_not_hidden_or_cached(self):
        self.factory.side_effect = RuntimeError("model unavailable")
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            self.recognizer.warmup()
        self.assertIsNone(self.recognizer._app)

    def test_unavailable_gpu_provider_fails_explicitly(self):
        with patch.dict(os.environ, {"FACE_ONNX_PROVIDER": "CUDAExecutionProvider"}):
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                self.recognizer.warmup()

    def test_per_call_threshold_overrides_default(self):
        # Similarity 0.58 -> distance 0.42: rejected at 0.40, accepted at 0.45.
        probe = np.zeros(512, np.float32)
        probe[0], probe[1] = 0.58, np.sqrt(1 - 0.58 ** 2)
        rows = np.array([self.vector])
        self.app.get.return_value = [types.SimpleNamespace(embedding=probe)]
        self.assertFalse(self.recognizer.verify(rows, self.frame)["verified"])
        eased = self.recognizer.verify(rows, self.frame, 0.45)
        self.assertTrue(eased["verified"])
        self.assertEqual(eased["threshold"], 0.45)
        for bad in (0, 1, float("nan")):
            with self.assertRaises(ValueError):
                self.recognizer.verify(rows, self.frame, bad)

    def test_invalid_threshold_fails(self):
        for threshold in (0, -1, 1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                FaceRecognizer(threshold=threshold)
