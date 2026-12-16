FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    MUJOCO_GL=osmesa NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYTHONPATH=/work/source/ambench:/work/source/ambench_learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libegl1 libosmesa6 libglib2.0-0 libgomp1 libglfw3 xvfb xauth xdotool \
    && apt-get clean
COPY jax-requirements.txt constraints.txt /opt/
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install -c /opt/constraints.txt -r /opt/jax-requirements.txt
ARG DEVICE=cpu
RUN --mount=type=cache,target=/root/.cache/pip if [ "$DEVICE" = cuda ]; then python -m pip install -c /opt/constraints.txt 'jax[cuda12]==0.8.1'; fi \
    && python -m pip check
WORKDIR /work
