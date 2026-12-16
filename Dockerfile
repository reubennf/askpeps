# Docker Hub mirror on AWS ECR: same official image, no Docker Hub pull limits.
FROM public.ecr.aws/docker/library/python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/app/models PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY prices.json ./
RUN uv sync --frozen --no-dev

# Build the index into the image, so the container starts ready to answer.
# CI passes BUILD_INDEX=0 to check the image quickly.
ARG BUILD_INDEX=1
RUN if [ "$BUILD_INDEX" = "1" ]; then askpeps download && askpeps index; fi

EXPOSE 8000
CMD ["askpeps", "serve", "--host", "0.0.0.0", "--port", "8000"]
