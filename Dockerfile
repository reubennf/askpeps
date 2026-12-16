FROM python:3.13-slim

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
RUN askpeps download && askpeps index

EXPOSE 8000
CMD ["askpeps", "serve", "--host", "0.0.0.0", "--port", "8000"]
