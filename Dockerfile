# Dockerfile — локальный GPU-образ для Практики 2 PandaPickCube (Windows + Docker Desktop + WSL2)
# Основа и версии пакетов совпадают с environment/Dockerfile репозитория ap-physicalai-1.
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    curl \
    wget \
    libgl1-mesa-glx \
    libgl1-mesa-dev \
    libglu1-mesa \
    libglu1-mesa-dev \
    libosmesa6-dev \
    libglew-dev \
    libglfw3 \
    libglfw3-dev \
    libegl1-mesa-dev \
    libegl1 \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# PyTorch (CUDA 12.4) — совместим с RTX 4060 Ti (Ada, sm_89)
RUN python3 -m pip install --no-cache-dir \
    torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# MuJoCo Playground 0.1.0 + RSL-RL 5.4.2 (API registry/wrapper_torch и MLPModel)
RUN python3 -m pip install --no-cache-dir \
    "playground[learning]==0.1.0" \
    "rsl-rl-lib==5.4.2"

# JAX для CUDA 12
RUN python3 -m pip install --no-cache-dir --upgrade "jax[cuda12]==0.6.2"

# MuJoCo и остальные зависимости
RUN python3 -m pip install --no-cache-dir \
    mujoco==3.5.0 \
    mujoco-mjx==3.5.0 \
    "gymnasium[mujoco]==1.3.0" \
    numpy==2.2.6 \
    "imageio[ffmpeg]==2.37.3" \
    tensorboard==2.21.0 \
    matplotlib \
    pandas \
    jupyterlab \
    ipywidgets

ENV MUJOCO_GL=egl
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all
ENV JUPYTER_TOKEN=panda

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

WORKDIR /workspace

EXPOSE 8888
CMD ["/usr/local/bin/entrypoint.sh"]
