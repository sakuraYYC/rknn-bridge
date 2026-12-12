# 转换镜像

安装命令行工具后，可以直接运行 `rknn-bridge convert`。第一次转换会在本机构建所选镜像，之后使用 Docker 的本地缓存。编译器运行在 Linux x86-64 容器内，构建和导出模型均可在 PC 上完成。Windows 需要将 Docker Desktop 切换到 Linux 容器。

| 本地镜像 | 容器环境 | 接受的目标参数 |
| --- | --- | --- |
| `rknn-bridge/toolkit1:1.7.5` | Ubuntu 20.04、Python 3.8 | rk1806、rk1808、rk3399pro、rv1109、rv1126 |
| `rknn-bridge/toolkit2:2.5.0` | Ubuntu 22.04、Python 3.10 | rk2118、rk3562、rk3566、rk3568、rk3576、rk3588、rv1103、rv1103b、rv1106、rv1106b、rv1126b |
| `rknn-bridge/rkllm:1.3.1` | 独立 Ubuntu 22.04、Python 3.10、PyTorch CPU | [语言模型专用](rkllm.md)，rk3588、rk3576、rv1126b、rk3562 |

RK3588S 使用 `rk3588` 作为编译目标。为 RV1126 系列选型时应核对具体后缀，RV1126 使用一代 SDK，RV1126B 使用二代 SDK。板端的 NPU 驱动和 runtime 版本应遵循开发板厂商的兼容性说明。[一代 SDK 与部署项目](https://github.com/rockchip-linux/rknn-toolkit/tree/v1.7.5) · [二代 SDK 平台列表](https://github.com/airockchip/rknn-toolkit2#support-platform)

## 提前准备镜像

在有网络的机器上从项目根目录执行所需的构建命令。

```console
docker build --platform linux/amd64 -t rknn-bridge/toolkit1:1.7.5 rknn_bridge/environments/toolkit1
docker build --platform linux/amd64 -t rknn-bridge/toolkit2:2.5.0 rknn_bridge/environments/toolkit2
docker build --platform linux/amd64 -t rknn-bridge/rkllm:1.3.1 rknn_bridge/environments/rkllm
```

构建阶段需要访问 Ubuntu 软件源、GitHub、PyPI 和 PyTorch 下载服务。一代 SDK 的完整压缩包约 678 MiB，构建时还会安装与该 SDK 配套的科学计算和训练框架依赖。项目只分发构建配方。固定版本的 SDK wheel 使用 SHA-256 校验，基础系统软件包和部分间接依赖由包管理器解析。可用 `docker save` 和 `docker load` 将同一个已构建镜像搬到离线机器，并保留上表中的本地标签。[一代发行包和官方校验值](https://github.com/rockchip-linux/rknn-toolkit/releases/tag/v1.7.5) · [二代 wheel 和哈希](https://pypi.org/project/rknn-toolkit2/2.5.0/#files)

运行以下命令读取镜像中实际安装的 SDK 版本。

```console
docker run --rm --platform linux/amd64 --entrypoint python3 rknn-bridge/toolkit1:1.7.5 -c "from rknn.api import RKNN; from importlib.metadata import version; print(version('rknn-toolkit'))"
docker run --rm --platform linux/amd64 --entrypoint python3 rknn-bridge/toolkit2:2.5.0 -c "from rknn.api import RKNN; from importlib.metadata import version; print(version('rknn-toolkit2'))"
```
