FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    DO_NOT_TRACK=1

WORKDIR /app

# Install uv for fast deterministic installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Install full workstation stack into the container environment
RUN uv pip install --system --no-cache ".[all]"

# Mount local workspace and pre-downloaded models read-only/read-write at runtime
VOLUME ["/workspace", "/models"]

EXPOSE 8000

ENTRYPOINT ["nishan"]
CMD [
    "serve",
    "--workspace", "/workspace",
    "--model-dir", "/models/embeddinggemma-2",
    "--embed-backend", "embeddinggemma2",
    "--vlm-backend", "medgemma",
    "--router-backend", "functiongemma",
    "--port", "8000"
]