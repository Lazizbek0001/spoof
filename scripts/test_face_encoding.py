"""Login to Face API and retrieve the logged-in user's face encoding.

Install:
    python -m pip install requests

Edit USERNAME and PASSWORD below, then run:
    python test_face_encoding.py

The actual API uses form login, then an OAuth2 bearer token:
    POST /api/auth/login
    GET  /api/me/face-encoding

The optional JSON file contains the encoding response, never login credentials
or the access token. Use response["embedding"] as the vector, not "face_encoding".
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import requests

# Edit these settings before running.
BASE_URL = "https://api-face.wcoin.uz"
USERNAME = ""
PASSWORD = ""
OUTPUT_FILE = "face_encoding.json"  # Set to None to disable saving.
SHOW_EMBEDDING = True
TIMEOUT = (5, 20)


class FaceAPIError(RuntimeError):
    """An API or response-validation failure safe to display in the terminal."""


def _json_response(response: requests.Response, endpoint: str) -> dict:
    if response.status_code != 200:
        messages = {
            401: "Authentication failed or the token has expired.",
            403: "This account is not allowed to access this endpoint.",
            404: "The endpoint or the user's face encoding was not found.",
            429: "Too many requests. Try again later.",
        }
        raise FaceAPIError(
            f"{endpoint}: HTTP {response.status_code}. "
            + messages.get(response.status_code, "Request failed.")
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise FaceAPIError(f"{endpoint}: expected a JSON response.") from exc
    if not isinstance(body, dict):
        raise FaceAPIError(f"{endpoint}: expected a JSON object.")
    return body


def get_user_face_encoding(
    username: str,
    password: str,
    base_url: str = BASE_URL,
) -> dict:
    """Authenticate and return face_id, profile_id, model_name and embedding.

    This reads /api/me/face-encoding for the account that just logged in;
    it does not fetch another user's profile or generate a new embedding.
    """
    base_url = base_url.rstrip("/")
    with requests.Session() as session:
        login = session.post(
            f"{base_url}/api/auth/login",
            data={
                "grant_type": "password",
                "username": username,
                "password": password,
            },
            timeout=TIMEOUT,
            allow_redirects=False,
        )
        token_data = _json_response(login, "/api/auth/login")
        token = token_data.get("access_token")
        token_type = token_data.get("token_type", "bearer")
        if not isinstance(token, str) or not token.strip():
            raise FaceAPIError("Login succeeded but access_token is missing.")
        if not isinstance(token_type, str) or token_type.lower() != "bearer":
            raise FaceAPIError("Login returned an unsupported token_type.")

        response = session.get(
            f"{base_url}/api/me/face-encoding",
            headers={"Authorization": f"Bearer {token}"},
            timeout=TIMEOUT,
            allow_redirects=False,
        )
        face = _json_response(response, "/api/me/face-encoding")

    required = ("face_id", "profile_id", "model_name", "embedding")
    if any(key not in face for key in required):
        raise FaceAPIError("Face encoding response is missing required fields.")
    if not isinstance(face["model_name"], str) or not face["model_name"]:
        raise FaceAPIError("Face encoding response has an invalid model_name.")
    vector = face["embedding"]
    if not isinstance(vector, list) or not vector:
        raise FaceAPIError("The user has no usable face encoding.")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in vector
    ):
        raise FaceAPIError("Embedding must contain finite numbers only.")
    if not any(value != 0 for value in vector):
        raise FaceAPIError("Embedding cannot be an all-zero vector.")
    return {key: face[key] for key in required}


def main() -> int:
    try:
        username = USERNAME.strip()
        if not username or not PASSWORD:
            raise FaceAPIError("Set USERNAME and PASSWORD at the top of this file.")

        face = get_user_face_encoding(username, PASSWORD, BASE_URL)
        print(f"Profile ID: {face['profile_id']}")
        print(f"Face ID: {face['face_id']}")
        print(f"Model: {face['model_name']}")
        print(f"Embedding dimensions: {len(face['embedding'])}")

        if face["model_name"] != "buffalo_l" or len(face["embedding"]) != 512:
            print(
                "Model mismatch: the updated spoof service expects buffalo_l "
                "with 512 dimensions. Do not compare vectors from different models.",
                file=sys.stderr,
            )

        if OUTPUT_FILE:
            output = Path(OUTPUT_FILE)
            output.write_text(json.dumps(face, indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8")
            print(f"Saved: {output}")
        if SHOW_EMBEDDING:
            print(json.dumps(face, indent=2, allow_nan=False))
        return 0
    except FaceAPIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
    except requests.RequestException:
        print("Error: Could not reach Face API over a verified HTTPS connection.",
              file=sys.stderr)
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
