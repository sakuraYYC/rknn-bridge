FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3 python3-venv libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/rkllm
ENV PATH="/opt/rkllm/bin:${PATH}"
RUN python3 -m pip install pip==24.3.1 setuptools==75.8.0 wheel==0.45.1
RUN python3 -m pip install numpy==1.26.4 Jinja2==3.1.4 pillow==10.4.0 \
    "https://download.pytorch.org/whl/cpu/torch-2.6.0%2Bcpu-cp310-cp310-linux_x86_64.whl" \
    "https://download.pytorch.org/whl/cpu/torchvision-0.21.0%2Bcpu-cp310-cp310-linux_x86_64.whl"
ARG RKLLM_WHEEL=rkllm_toolkit-1.3.1-cp310-cp310-linux_x86_64.whl
ADD --checksum=sha256:3b2dd5749d72ee6f02e651421a6e52153914e619776f3e5f7b2cae7885f2ea1b https://raw.githubusercontent.com/airockchip/rknn-llm/f7390530443bf84f0394255a449d7cbe81e69d1c/rkllm-toolkit/packages/${RKLLM_WHEEL} /tmp/${RKLLM_WHEEL}
RUN python3 -m pip install "/tmp/${RKLLM_WHEEL}" && python3 -m pip check \
    && python3 -c "from rkllm.api import RKLLM" && rm "/tmp/${RKLLM_WHEEL}"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLCONFIGDIR=/tmp/matplotlib
