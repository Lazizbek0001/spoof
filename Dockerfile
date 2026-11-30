# syntax=docker/dockerfile:1

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    INSIGHTFACE_ROOT=/opt/insightface \
    OMP_NUM_THREADS=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libgl1 \
      libglib2.0-0 \
      libegl1 \
      libgles2 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-gpu.txt .

RUN --mount=type=bind,from=wheels,target=/wheels,readonly \
    pip install \
      --no-cache-dir \
      --no-index \
      --find-links=/wheels \
      -r requirements-gpu.txt

COPY . .

# Download buffalo_l at build time so startup does not need network access.
RUN FACE_ONNX_PROVIDER=CPUExecutionProvider python -c "from src.recognition import FaceRecognizer; FaceRecognizer().warmup()"

EXPOSE 8000

CMD ["python", "main.py"]
