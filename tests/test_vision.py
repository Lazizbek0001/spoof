"""Optional real CPU model/codec smoke tests. No face-accuracy claims."""
import base64
import io
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    import cv2
    import numpy as np
    import torch
    from PIL import Image, PngImagePlugin
    import fastapi
    import dotenv
    VISION_AVAILABLE = True
except ImportError:
    VISION_AVAILABLE = False


@unittest.skipUnless(VISION_AVAILABLE, "Install vision dependencies for CPU smoke tests")
class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"API_KEY": "unit-test-only-key"}):
            from src import helpers
        from src.frame_security import frame_fingerprint
        from face_util import anti_spoof_infer
        cls.helpers = helpers
        cls.fingerprint = staticmethod(frame_fingerprint)
        cls.infer = anti_spoof_infer

    def image(self, size=(120, 80), metadata=None):
        output = io.BytesIO()
        Image.new("RGB", size, (30, 80, 110)).save(output, format="PNG", pnginfo=metadata)
        return output.getvalue()

    def test_decode_limits_and_invalid_base64(self):
        for bad in ("!not-base64!", b"not an image", b"", None):
            self.assertIsNone(self.helpers.decode_frame(bad))
        self.assertIsNone(self.helpers.decode_frame(b"a" * (self.helpers.settings.max_frame_bytes + 1)))
        with patch.object(self.helpers, "settings",
                          replace(self.helpers.settings, max_frame_pixels=100)):
            self.assertIsNone(self.helpers.decode_frame(self.image()))

    def test_resize_and_exif_orientation(self):
        with patch.object(self.helpers, "settings",
                          replace(self.helpers.settings, max_frame_side=60)):
            frame = self.helpers.decode_frame(self.image())
            self.assertEqual(frame.shape[:2], (40, 60))
        output = io.BytesIO()
        image = Image.new("RGB", (30, 10), "blue")
        exif = image.getexif()
        exif[274] = 6
        image.save(output, format="JPEG", exif=exif)
        self.assertEqual(self.helpers.decode_frame(output.getvalue()).shape[:2], (30, 10))

    def test_fingerprint_ignores_metadata_but_not_pixels(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("nonce", "changed")
        plain = self.helpers.decode_frame(self.image())
        changed = self.helpers.decode_frame(self.image(metadata=metadata))
        self.assertEqual(self.fingerprint(plain), self.fingerprint(changed))
        changed[:] = 0
        self.assertNotEqual(self.fingerprint(plain), self.fingerprint(changed))
        encoded = base64.b64encode(self.image()).decode()
        self.assertEqual(self.fingerprint(plain),
                         self.fingerprint(self.helpers.decode_frame("data:image/png;base64," + encoded)))

    def test_real_cpu_model_load_and_batch_inference(self):
        predictor = self.infer.get_antispoof_model()
        self.assertEqual(len(predictor.models), 2)
        prediction = predictor.predict_batch([
            np.zeros((2, model.h_input, model.w_input, 3), np.uint8)
            for model in predictor.models
        ])
        self.assertEqual(prediction.shape, (2, 3))
        self.assertTrue(np.isfinite(prediction).all())
        np.testing.assert_allclose(prediction.sum(axis=1), [2, 2], atol=1e-5)

    def test_empty_frame_has_no_face(self):
        item, early = self.infer.prepare_antispoof(np.zeros((240, 320, 3), np.uint8))
        self.assertIsNone(item)
        self.assertEqual(early[0], False)

    def test_nonfinite_predictions_fail_closed(self):
        item = self.infer.AntiSpoofInput([], False, "ok")
        for values in ([np.nan, 1, 0], [0, np.inf, 0], [0, 0, 0]):
            result = self.infer.finalize_antispoof(item, np.array(values))
            self.assertFalse(result[0])
