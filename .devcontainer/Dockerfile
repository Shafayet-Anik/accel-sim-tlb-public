FROM --platform=linux/amd64 ghcr.io/accel-sim/accel-sim-framework:Ubuntu-24.04-cuda-12.8

# Remove problematic NVIDIA devtools repo (unsigned) and install socat for Antigravity port forwarding
RUN rm -f /etc/apt/sources.list.d/nvidia.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends socat && \
    rm -rf /var/lib/apt/lists/*
