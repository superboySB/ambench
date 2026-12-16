# syntax=docker/dockerfile:1.7
# Build with the pinned ext/openpi checkout as context.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04@sha256:17e2934e1fa96152b14f78078bfbafd0f00f391df995dc6c641a720fce1202bb
COPY --from=ghcr.io/astral-sh/uv:0.7.13@sha256:6c1e19020ec221986a210027040044a5df8de762eb36d5240e382bc41d7a9043 /uv /uvx /usr/local/bin/
ENV DEBIAN_FRONTEND=noninteractive UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/openpi/.venv HF_HOME=/data/cache/huggingface \
    OPENPI_DATA_HOME=/data/cache/openpi WANDB_MODE=disabled LD_LIBRARY_PATH="" PYTHONPATH=/work/source/ambench_learn \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates \
    cmake git git-lfs libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 ninja-build pkg-config python3 zstd \
    && apt-get clean
WORKDIR /opt/openpi
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv python install 3.11.9 \
    && uv venv --python 3.11.9 /opt/openpi/.venv \
    && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --no-dev \
    && /opt/openpi/.venv/bin/python -c "from openpi.training.config import get_config; [get_config(f'{v}_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative') for v in ('pi0','pi05')]"
ENTRYPOINT ["/opt/openpi/.venv/bin/python"]
