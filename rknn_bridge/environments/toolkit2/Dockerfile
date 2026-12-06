FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-venv libgl1 libglib2.0-0 libgomp1 libsm6 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/rknn
ENV PATH="/opt/rknn/bin:${PATH}"
RUN python3 -m pip install pip==24.3.1 setuptools==75.8.0
# Use the CPU build of PyTorch for host-side conversion.
RUN python3 -m pip install \
    "https://download.pytorch.org/whl/cpu/torch-2.2.0%2Bcpu-cp310-cp310-linux_x86_64.whl"
RUN python3 -m pip install \
        numpy==1.26.4 protobuf==4.25.4 onnx==1.16.1 onnxruntime==1.18.1 \
        scipy==1.11.4 opencv-python==4.10.0.84 psutil==6.1.1 \
        ruamel.yaml==0.18.10 tqdm==4.67.1 fast-histogram==0.14 \
        "https://files.pythonhosted.org/packages/70/5f/036fc881ecd82662aa63889b1d6477bd8363d56ff394c5bb01330023ffdb/rknn_toolkit2-2.5.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl#sha256=7dead4048d60f9cf29dc6017cf0f1dbb30f5f1d4f227c5e2e6739d9fe3e5eec6" \
    && python3 -m pip check \
    && python3 -c "from rknn.api import RKNN"
