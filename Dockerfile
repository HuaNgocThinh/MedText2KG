# Multi-stage Dockerfile for MedText2KG Clinical API & Workstation
# Base Stage: Builder
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

# Install uv for fast, reliable dependency resolution
COPY --from=ghcr.io/astral-sh/uv:0.4.18 /uv /uvx /bin/

# Copy dependency manifests
COPY pyproject.toml README.md ./

# Create virtual environment and install core runtime dependencies
RUN uv venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN uv pip install --no-cache-dir \
    "fastapi>=0.110.0" \
    "uvicorn[standard]>=0.28.0" \
    "pydantic>=2.6.0" \
    "pydantic-settings>=2.2.0" \
    "pyyaml>=6.0.1" \
    "neo4j>=5.18.0" \
    "httpx>=0.27.0" \
    "redis>=5.0.0" \
    "psutil>=5.9.0"

# Stage 2: Runtime
FROM python:3.12-slim AS runtime

# Install curl for health probes
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Security: Create non-root user medtext2kg with UID 10001
RUN groupadd -g 10001 medtext2kg && \
    useradd -u 10001 -g medtext2kg -m -s /bin/bash medtext2kg

# Copy virtualenv from builder
COPY --from=builder /opt/venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Create persistent storage directories with non-root ownership
RUN mkdir -p /app/data/audit /app/data/dlq /app/logs /app/audit /app/dlq && \
    chown -R medtext2kg:medtext2kg /app

# Copy application code, frontend workstation, and configurations
COPY --chown=medtext2kg:medtext2kg src/ /app/src/
COPY --chown=medtext2kg:medtext2kg frontend/ /app/frontend/
COPY --chown=medtext2kg:medtext2kg configs/ /app/configs/
COPY --chown=medtext2kg:medtext2kg pyproject.toml /app/

# Environment configurations
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    FRONTEND_DIR=/app/frontend

# Switch to non-root user
USER 10001:10001

EXPOSE 8000

# Liveness probe
HEALTHCHECK --interval=10s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health/live || exit 1

# Start FastAPI entrypoint
CMD ["uvicorn", "medtext2kg.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
