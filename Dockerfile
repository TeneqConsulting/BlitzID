# syntax=docker/dockerfile:1.7

# Image contains only code and dependencies — NO model weights.
# Weights are mounted/populated at deploy time under their upstream
# licenses (see THIRD_PARTY_NOTICES.md); Compose runs a one-shot models
# service to populate the /models volume before the API starts.
#
# ── Builder: install deps ─────────────────────────────────────
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
COPY README.md LICENSE THIRD_PARTY_NOTICES.md pyproject.toml uv.lock ./
COPY LICENSES/ LICENSES/
COPY src/ src/
COPY scripts/ scripts/
COPY deploy/ deploy/
# Every runtime feature ships in the image: the HTTP API (api), face
# detection/verification, OCR, MRZ, barcode reading, and LLM-backed
# structured extraction in the core, plus the bundled scripts (scripts).
# Only the API extra and dev toolchain are outside the core.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra api --extra scripts
# Strip model weights bundled inside third-party wheels (rapidocr ships its
# default PP-OCR ONNX files, onnxruntime ships tiny test ONNX fixtures) so
# the image carries no model weights at all. Compose's models service or a
# mounted /models volume supplies them at deploy time.
RUN rm -f /app/.venv/lib/python3.12/site-packages/rapidocr/models/*.onnx \
    /app/.venv/lib/python3.12/site-packages/onnxruntime/datasets/*.onnx \
    && if find /app/.venv -type f \( \
        -name '*.onnx' -o -name '*.pt' -o -name '*.safetensors' \
        -o -name '*.tflite' -o -name '*.gguf' \
    \) -print | grep -q .; then \
        echo "ERROR: model weights remain under /app/.venv:" >&2; \
        find /app/.venv -type f \( \
            -name '*.onnx' -o -name '*.pt' -o -name '*.safetensors' \
            -o -name '*.tflite' -o -name '*.gguf' \
        \) -print >&2; \
        exit 1; \
    fi

# ── Runtime: venv + empty /models mount point, non-root ─────────
FROM python:3.12-slim
ARG BLITZID_BUILD_REVISION
COPY --from=builder /app /app
ENV BLITZID_BUILD_REVISION=$BLITZID_BUILD_REVISION
ENV BLITZID_MODELS_DIR=/models
ENV PYDANTIC_AI_NO_BANNER=1
ENV PATH=/app/.venv/bin:$PATH
# Scripts reference fixtures via relative "images/" paths, and the
# smoke tests run from the repo root.
WORKDIR /app
RUN useradd --create-home appuser \
    && mkdir -p /models /var/log/blitzid \
    && chown -R appuser:appuser /models /var/log/blitzid
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=3).status == 200 else 1)"]
CMD ["uvicorn", "blitzid.api:app", "--host", "0.0.0.0", "--port", "8000", "--log-config", "/app/deploy/logging-api.json"]
