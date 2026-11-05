# Browser camera verification

The old test_face_encoding.html page only fetches the stored vector. It does
not connect the camera to the spoof service. The new pair of files adds the
complete browser workflow.

Keep these two files together:
- serve_spoof_web.py
- test_spoof_web.html

In serve_spoof_web.py, edit SPOOF_API_KEY to the remote server's API_KEY.
The remote URL defaults to wss://spoof.wcoin.uz/ws/stream. The key stays in
the local Python gateway and is never returned by its /config endpoint.
Username/password can be entered in the browser or set as variables near
the top of the HTML script. There is no localStorage/sessionStorage use.

Install on your PC:

```powershell
pip install fastapi uvicorn httpx "websockets>=14,<18"
```

Stop any old test server occupying port 8080 with Ctrl+C in its terminal.
From the directory containing the files:

```powershell
python .\serve_spoof_web.py
```

Open http://127.0.0.1:8080/ and allow the camera. Do not double-click the HTML
file. Localhost HTTP supports browser camera access; use the same PC where
the gateway is running. This gateway intentionally binds only to loopback.
The production spoof.wcoin.uz service is an API; adding a domain does not
automatically create a camera test page there.

The browser logs in through /api/auth/login (form data), fetches the saved
/api/me/face-encoding with a bearer token, then opens the gateway's WebSocket.
The gateway connects to the remote spoof server with the x-api-key header
that a browser WebSocket cannot set. It forwards the reference, binary JPEG
frames and server messages. Only one frame is in flight; camera capture and
the socket stop after a final result or when Stop is clicked.

The page displays liveness, live/window scores, identity state, consecutive
matches, prompts and a capped event log. It exports only the final server
result, not login responses or saved embeddings.

## Diagnosing face_not_matched

Liveness=true means the anti-spoof stage passed. It does not imply that the
person matches the account's saved embedding. The old final response only
included matches=0, which does not distinguish a missing identity face from
a measured distance above threshold.

Deploy the updated src/session.py on the remote spoof service and restart
that service to get identity diagnostics in ack/action_result/final messages:

- model and number of identity checks
- whether a usable single face was returned by the identity recognizer
- last and best cosine distances, similarity and configured threshold

These fields do not alter thresholds, matching rules or failure timing.
Distance <= threshold is a match. If face_found=false, the identity pipeline
did not return a usable single face; do not interpret it as an ordinary high
distance. If distances are high for the correct person, check the account's
enrollment photo and compare model weights/alignment with FACE API. The name
buffalo_l alone is not proof that two deployments use identical ONNX files.
Do not increase the threshold simply to make a failing test pass.

Diagnostics are absent until the updated server code is deployed. The page
still works with older servers, displaying Not reported for missing values.
Real camera verification and the deployed FACE model were not tested locally;
automated checks use mocked API/recognizer/remote WebSocket behavior.
