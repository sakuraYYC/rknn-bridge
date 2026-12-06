FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl unzip python3 python3-dev python3-venv build-essential \
        cmake protobuf-compiler libprotobuf-dev libgl1 libglib2.0-0 libsm6 \
        libgomp1 libopenblas0 libgfortran5 libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/rknn
ENV PATH="/opt/rknn/bin:${PATH}"
# The 2023 SDK requires packages with legacy setup.py and version metadata.
RUN python3 -m pip install pip==24.0 wheel==0.42.0 setuptools==59.8.0
RUN curl --fail --location --silent --show-error --retry 3 \
        https://github.com/rockchip-linux/rknn-toolkit/releases/download/v1.7.5/rknn-toolkit-v1.7.5-packages.zip \
        -o /tmp/toolkit.zip \
    && echo '62852591310d23f1ae9205d73109ce7d86414c8aae79e03e606b0406263e20de  /tmp/toolkit.zip' | sha256sum -c - \
    && unzip -j /tmp/toolkit.zip packages/rknn_toolkit-1.7.5-cp38-cp38-linux_x86_64.whl -d /tmp \
    && rm /tmp/toolkit.zip

RUN python3 -m pip install \
        /tmp/rknn_toolkit-1.7.5-cp38-cp38-linux_x86_64.whl \
        tensorflow==2.2.0 mxnet==1.5.0 onnxoptimizer==0.3.13 \
        scikit-learn==0.24.2 Werkzeug==2.0.3 h5py==2.10.0 \
        "https://download.pytorch.org/whl/cpu/torch-1.10.0%2Bcpu-cp38-cp38-linux_x86_64.whl" \
        "https://download.pytorch.org/whl/cpu/torchvision-0.11.1%2Bcpu-cp38-cp38-linux_x86_64.whl" \
    && rm /tmp/rknn_toolkit-1.7.5-cp38-cp38-linux_x86_64.whl \
    && python3 -m pip check \
    && python3 -c "from rknn.api import RKNN"
