import os
import unittest
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("API_KEY", "test-key")

try:
    import cv2
    import httpx
    import numpy as np
    from src import app as app_module
    from src.config import settings
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


def jpeg(value: int) -> bytes:
    """A solid-colour JPEG; the fake recogniser reads the colour as identity."""
    image = np.full((64, 64, 3), value, np.uint8)
    return cv2.imencode(".jpg", image)[1].tobytes()


class FakeRecognizer:
    MODEL = "buffalo_l"
    DIM = 512

    def describe(self, frame):
        value = int(round(frame.mean() / 50))  # 0 = no face; >0 = person id
        if value == 0:
            raise ValueError("exactly_one_face_required")
        vector = np.zeros(self.DIM, np.float32)
        vector[value] = 1.0
        return {"embedding": vector, "det_score": 0.9, "bbox": [1.0, 2.0, 3.0, 4.0]}


@unittest.skipUnless(HAS_DEPS, "httpx, OpenCV and the app dependencies are required")
class VectorEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pool = ThreadPoolExecutor(2)
        state = app_module.app.state
        state.cpu_pool = self.pool
        state.recog_pool = self.pool
        state.recognizer = FakeRecognizer()
        state.active_embeddings = 0
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app_module.app),
                                        base_url="http://test")
        self.headers = {"x-api-key": settings.api_key}

    async def asyncTearDown(self):
        await self.client.aclose()
        self.pool.shutdown()

    async def post(self, files, headers=None):
        return await self.client.post("/vectors", files=files,
                                      headers=self.headers if headers is None else headers)

    async def test_requires_api_key(self):
        for headers in ({}, {"x-api-key": "wrong"}):
            response = await self.post([("images", ("a.jpg", jpeg(100)))], headers)
            self.assertEqual(response.status_code, 401)

    async def test_returns_ready_reference_for_same_person(self):
        response = await self.post([("images", ("a.jpg", jpeg(100))),
                                    ("images", ("b.jpg", jpeg(100)))])
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["model"], body["dim"], body["count"], body["failed"]),
                         ("buffalo_l", 512, 2, 0))
        reference = body["reference"]
        self.assertEqual(reference["type"], "reference")
        self.assertEqual(reference["model_name"], "buffalo_l")
        self.assertEqual(len(reference["embeddings"]), 2)
        self.assertEqual(len(reference["embeddings"][0]), 512)
        self.assertEqual([r["embedding_index"] for r in body["results"]], [0, 1])
        self.assertEqual(body["results"][0]["filename"], "a.jpg")
        self.assertNotIn("embedding", body["results"][0])
        self.assertEqual(app_module.app.state.active_embeddings, 0)

    async def test_partial_failure_is_reported(self):
        response = await self.post([("images", ("face.jpg", jpeg(100))),
                                    ("images", ("blank.jpg", jpeg(0))),
                                    ("images", ("text.jpg", b"not an image"))])
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["count"], body["failed"]), (1, 2))
        errors = [r.get("error") for r in body["results"]]
        self.assertEqual(errors, [None, "exactly_one_face_required", "cannot_decode_image"])

    async def test_no_usable_face_is_422(self):
        response = await self.post([("images", ("blank.jpg", jpeg(0)))])
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"]["error"], "no_usable_face")

    async def test_different_people_are_rejected(self):
        response = await self.post([("images", ("a.jpg", jpeg(100))),
                                    ("images", ("b.jpg", jpeg(200)))])
        self.assertEqual(response.status_code, 422)
        detail = response.json()["detail"]
        self.assertEqual(detail["error"], "faces_do_not_match")
        self.assertEqual(detail["max_pair_distance"], 1.0)

    async def test_missing_or_too_many_files_are_400(self):
        response = await self.client.post("/vectors", headers=self.headers, data={"x": "1"})
        self.assertEqual(response.status_code, 400)
        files = [("images", (f"{i}.jpg", jpeg(100))) for i in range(app_module.MAX_VECTOR_IMAGES + 1)]
        response = await self.post(files)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(app_module.app.state.active_embeddings, 0)

    async def test_declared_oversized_body_is_413(self):
        headers = {**self.headers, "content-length": str(10 ** 9),
                   "content-type": "multipart/form-data; boundary=x"}
        response = await self.client.post("/vectors", headers=headers, content=b"")
        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()
