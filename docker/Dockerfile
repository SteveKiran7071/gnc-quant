# Slim CPU-only runtime image for k3s deployment (onnxruntime + lightgbm, no CUDA)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Install ONLY core runtime dependencies (excludes dev and PyTorch training group)
RUN uv sync --frozen --no-default-groups

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "python", "-m", "gnc_quant"]
