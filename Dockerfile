FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data ./data
COPY scripts ./scripts

FROM python:3.12-slim

RUN useradd --create-home --uid 10001 runner
WORKDIR /app

COPY --from=builder /app /app

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN mkdir -p /app/out && chown -R runner:runner /app/out
USER runner

ENTRYPOINT ["python", "-m", "illiquid.cli"]
CMD ["run", "--in", "data", "--out", "out"]
