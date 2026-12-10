FROM ghcr.io/astral-sh/uv:0.12.5 AS uv

FROM node:22.19.0-bookworm-slim AS replay-frontend

WORKDIR /build/replay/frontend
COPY src/roboracer_sim/replay/frontend/package.json \
     src/roboracer_sim/replay/frontend/package-lock.json ./
RUN npm ci
COPY src/roboracer_sim/replay/frontend ./
RUN npm run build

FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG ROBORACER_EXTRAS="--extra training --extra viewer"

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        libegl1 \
        libgl1 \
        libglvnd0 \
        libx11-6 \
        libxcursor1 \
        libxi6 \
        libxinerama1 \
        libxrandr2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl \
    ROBORACER_SIM_ROLLOUT_DIR=/data/rollouts \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app
RUN uv python install 3.13

# Resolve the locked third-party environment in a cacheable layer. Set
# ROBORACER_EXTRAS="--extra training --extra viewer --extra cuda" at build time
# for a Linux/NVIDIA image; the default image remains portable and CPU-only.
COPY pyproject.toml uv.lock README.md LICENSE .python-version ./
RUN uv sync --locked --no-dev --no-default-groups --no-install-project ${ROBORACER_EXTRAS}

COPY src ./src
COPY examples ./examples
COPY --from=replay-frontend /build/replay/static ./src/roboracer_sim/replay/static
RUN uv sync --locked --no-dev --no-default-groups ${ROBORACER_EXTRAS}

VOLUME ["/data/rollouts"]
EXPOSE 8000

CMD ["roboracer-viewer", "--root", "/data/rollouts", "--host", "0.0.0.0", "--port", "8000"]
