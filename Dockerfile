# Fusion Workflow — LiteLLM Proxy runtime image
# Build: docker build -t fusion-workflow .
# Run:   docker run -p 4000:4000 -e COMMANDCODE_API_KEY=... fusion-workflow

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app

# Copy dependency definitions and install into a virtual environment
COPY pyproject.toml uv.lock ./
# Proxy image needs litellm[proxy] + prisma (fusion[proxy] extra)
RUN uv sync --no-dev --extra proxy --no-install-project

# Copy project assets
COPY src/ ./src/
COPY prompts/ ./prompts/
COPY config/ ./config/

RUN uv sync --no-dev --extra proxy

FROM python:3.12-slim-bookworm AS runtime

WORKDIR /app

# Copy the virtual environment and project files from the builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/prompts /app/prompts
COPY --from=builder /app/config /app/config

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"

# Start the LiteLLM proxy on port 4000
EXPOSE 4000
CMD ["litellm", "--config", "config/litellm_config.yaml", "--port", "4000", "--num_workers", "2"]
