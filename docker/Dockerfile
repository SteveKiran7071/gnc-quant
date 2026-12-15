# Slim CPU-only runtime image for k3s deployment (onnxruntime + lightgbm, zero PyTorch/CUDA)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY artifacts/models ./models

# Install ONLY core runtime dependencies (excludes dev and PyTorch training group)
RUN uv sync --frozen --no-default-groups

EXPOSE 8000

ENTRYPOINT ["uv", "run", "--no-sync", "python", "-m", "gnc_quant"]
CMD ["--full-universe", "--strategy", "ensemble", "--onnx-model", "/app/models/universal_gnc_sequence.onnx", "--lgbm-model", "/app/models/universal_gnc_lgbm.txt", "--model-version-file", "/app/models/champion_version.json", "--poll-seconds", "300"]
