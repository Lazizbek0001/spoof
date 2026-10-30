# FACE API model compatibility

The live API response reports `model_name=buffalo_l`. The old spoof recognizer
used DeepFace Facenet512. Those 512-value vectors are incompatible.

The replacement `src/recognition.py` uses standard InsightFace FaceAnalysis
with `name="buffalo_l"`, BGR input, 640x640 detection, five-point alignment
inside InsightFace, L2 normalization and cosine distance. Only detection and
recognition modules load. One cached instance is serialized under a lock;
ONNX intra-op/inter-op threads are bounded to 2/1.

The deployed FACE API's extraction implementation and model weights were not
available to verify. This assumes its `buffalo_l` label refers to the standard
unmodified package. Use the same ONNX weights and preprocessing as enrollment.

On the spoof server, in its existing virtual environment:

```bash
pip install -r requirements-recognition.txt
```

The added requirements install the CPU ONNX runtime. For CUDA, use
`onnxruntime-gpu` instead of `onnxruntime`; do not install both together.
Existing main CPU/GPU lock files and the old Docker build are not regenerated
by this targeted patch. If building an image, include the new dependencies
in its wheel set/install step and warm up `FaceRecognizer`, replacing the
old DeepFace model-download step. Native inference dependencies were not
installed or tested together locally.

The first startup downloads buffalo_l under `~/.insightface/models/buffalo_l`
if missing. For restricted networks, provision the same model directory used
by FACE API and set `INSIGHTFACE_ROOT` to its parent root. Downloads happen
during warmup before the server becomes ready, not for each verification.

Optional spoof environment variables:

```dotenv
FACE_ONNX_PROVIDER=CPUExecutionProvider
FACE_COSINE_DISTANCE_THRESHOLD=0.40
# INSIGHTFACE_ROOT=/home/spoof/.insightface
```

0.40 is an initial cosine-distance threshold, equivalent to requiring cosine
similarity >=0.60. It is not a calibrated accuracy guarantee. Measure genuine
and impostor samples from your cameras before production use.

After replacing the server files and installing dependencies:

```bash
sudo systemctl restart spoof
sudo journalctl -u spoof -n 80 --no-pager
```

Only after the server is migrated, change the Python camera client:

```python
EXPECTED_MODEL = "buffalo_l"
EXPECTED_DIMENSIONS = 512
```

The updated client also sends `model_name` with its reference. The session
rejects explicitly mismatched model metadata; older references without
metadata remain accepted for protocol compatibility.

Re-enroll any spoof-specific references produced by the old `/embed` endpoint:
they were Facenet512. Existing FACE API buffalo_l references remain usable
provided they use the standard weights/preprocessing assumed above.

Validation covers numerical matching, rejection of different identities,
invalid vectors, multi-face rejection, one-time loading, provider selection,
startup failures and protocol metadata, with a mocked InsightFace backend.
No live camera, downloaded buffalo_l model or production identity accuracy
was tested. No changes have been pushed for this fix.
