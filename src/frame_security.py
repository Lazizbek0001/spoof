"""Small CPU adapter for replay evidence; no model allocation."""
import hashlib

import cv2


def frame_fingerprint(frame) -> bytes:
    # Hash decoded, downsampled pixels so changing JPEG metadata does not help.
    thumbnail = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
    return hashlib.blake2b(thumbnail.tobytes(), digest_size=16).digest()
