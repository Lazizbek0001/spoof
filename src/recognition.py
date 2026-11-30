from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

class FaceRecognizer:
    """
    Standard InsightFace buffalo_l embeddings. Input is BGR; InsightFace
    performs alignment and recognition. One model pack is shared under a lock.
    Use the same buffalo_l weights as FACE API. The distance threshold is an
    initial test value and must be calibrated with genuine/impostor samples.
    """

    MODEL = "buffalo_l"
    DETECTOR = "scrfd"
    DIM = 512

    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = float(
            threshold if threshold is not None
            else os.getenv("FACE_COSINE_DISTANCE_THRESHOLD", "0.40")
        )
        if not np.isfinite(self.threshold) or not 0 < self.threshold < 1:
            raise ValueError("FACE_COSINE_DISTANCE_THRESHOLD must be between 0 and 1")
        self._app = None
        self._lock = threading.Lock()

    def _get_app(self):
        """Call while holding _lock; model construction happens once."""
        if self._app is None:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis

            requested = os.getenv("FACE_ONNX_PROVIDER", "auto").strip()
            available = ort.get_available_providers()
            if requested == "auto":
                requested = ("CUDAExecutionProvider" if "CUDAExecutionProvider" in available
                             else "CPUExecutionProvider")
            if requested not in ("CPUExecutionProvider", "CUDAExecutionProvider"):
                raise ValueError("FACE_ONNX_PROVIDER must be auto, CPUExecutionProvider or CUDAExecutionProvider")
            if requested not in available:
                raise RuntimeError(f"ONNX provider not installed: {requested}")
            providers = [requested]
            if requested != "CPUExecutionProvider":
                providers.append("CPUExecutionProvider")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            app = FaceAnalysis(
                name=self.MODEL,
                root=os.path.expanduser(os.getenv("INSIGHTFACE_ROOT", "~/.insightface")),
                allowed_modules=["detection", "recognition"],
                providers=providers,
                sess_options=options,
            )
            app.prepare(ctx_id=0 if requested == "CUDAExecutionProvider" else -1,
                        det_size=(640, 640), det_thresh=0.5)
            self._app = app
        return self._app

    def warmup(self) -> None:
        # Let startup fail if the required model cannot load.
        with self._lock:
            self._get_app().get(np.zeros((640, 640, 3), np.uint8))

    @staticmethod
    def normalize(vector) -> np.ndarray:
        values = np.asarray(vector, dtype=np.float32).ravel()
        if values.shape != (FaceRecognizer.DIM,) or not np.isfinite(values).all():
            raise ValueError("invalid_embedding")
        norm = float(np.linalg.norm(values))
        if norm <= 0 or not np.isfinite(norm):
            raise ValueError("invalid_embedding")
        return values / norm

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.describe(image_bgr)["embedding"]

    def describe(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Embedding plus detection details of the single face in the image.
        ValueError if the image is empty or has zero or several faces."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("empty_image")
        with self._lock:
            faces = self._get_app().get(image_bgr)
            if len(faces) != 1:
                raise ValueError("exactly_one_face_required")
            face = faces[0]
            embedding = self.normalize(face.embedding)
        bbox = getattr(face, "bbox", None)
        det_score = getattr(face, "det_score", None)
        return {
            "embedding": embedding,
            "det_score": None if det_score is None else round(float(det_score), 4),
            "bbox": None if bbox is None else [round(float(v), 1) for v in np.ravel(bbox)[:4]],
        }

    def verify(
        self, references: np.ndarray, frame_bgr: np.ndarray, threshold: float | None = None,
    ) -> dict[str, Any]:
        """
        references: (N, DIM) normalised vectors; the closest one decides.
        threshold: cosine distance accepted as a match for this call
        (the eased no-challenge policy); defaults to the configured one.
        ValueError if the frame has no detectable face.
        """
        limit = self.threshold if threshold is None else float(threshold)
        if not np.isfinite(limit) or not 0 < limit < 1:
            raise ValueError("invalid_threshold")
        rows = np.asarray(references, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != self.DIM or not len(rows):
            raise ValueError("invalid_references")
        rows = np.stack([self.normalize(row) for row in rows])
        probe = self.embed(frame_bgr)
        similarity = float(np.clip(np.max(rows @ probe), -1.0, 1.0))
        distance = 1.0 - similarity
        return {"verified": distance <= limit, "distance": distance,
                "similarity": similarity, "threshold": limit, "model": self.MODEL}
