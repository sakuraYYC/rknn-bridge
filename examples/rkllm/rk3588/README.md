# Qwen2.5 0.5B 转 RKLLM，再部署到 RK3588

本例对应 Studio 0.17.0 的轻量双引擎包。电脑用 RKLLM-Toolkit 1.3.1 处理权重，开发板通过 RKLLM Runtime 调用 NPU。参阅 [Rockchip 部署说明](https://github.com/airockchip/rknn-llm/blob/f7390530443bf84f0394255a449d7cbe81e69d1c/README.md) 与 [1.3.1 安装包](https://github.com/airockchip/rknn-llm/tree/f7390530443bf84f0394255a449d7cbe81e69d1c/rkllm-toolkit/packages)。

## 已有单文件包

把可信来源的 `rk3588.pyz` 与 `rk3588.pyz.sha256` 放在同一目录。在开发板的这个目录中运行以下命令，无需管理员权限。

```sh
sha256sum -c rk3588.pyz.sha256 && python3 -I rk3588.pyz npu --serve
```

- 目标为 RK3588 / RK3588S、ARM64 Linux、Python 3.9 以上、glibc 2.34 以上。需要 libstdc++、libgomp 和可读的 RKNPU 驱动版本。执行 `cat /sys/module/rknpu/version` 查看。本版要求至少 0.9.7。
- 安装在 `~/bridge-rk3588-dual-0.17.0`。从外接存储运行，主目录至少留 1.5 GiB。在同一分区保存安装文件时，建议预留 3 GiB。再次运行时复用该目录，不覆盖已有文件。
- `npu` 要求实际引擎为 NPU，使用 `pc/model.rkllm`。驱动不符可在校验后单独运行 `python3 -I rk3588.pyz cpu --serve`，此时使用 ARM CPU 上的 GGUF。CPU 与 NPU 分别至少需要 1200 和 1536 MiB 可用内存。CPU 还需支持 FP16 和点积指令。
- 终端输出自检回执路径。检查 `requested`、`engine`、`status`、`fallback`、`hardware.driver` 和模型摘要。成功后打开板端 http://127.0.0.1:8768/ 。Ctrl+C 停止。省略 `--serve` 只安装并自检。单题通过不代表模型完成业务验收。
- 电脑上可以单独运行 `python -I rk3588.pyz verify` 复核已信任的单文件包内部清单，不执行模型。务必先从独立来源核对外部摘要。

## 在电脑复现

先准备 [指定的 HF 原始权重](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 和匹配的分词器、配置文件。下面的命令从仓库根目录运行，主机 Python 至少 3.10。需要 Linux AMD64 Docker 引擎。若本机已经有镜像，跳过镜像构建。

```sh
docker build --platform linux/amd64 -t rknn-bridge/rkllm:1.3.1 rknn_bridge/environments/rkllm
```

在新的输出目录运行两档验收。下面假定权重目录为 `models/Qwen2.5-0.5B-Instruct`。

```sh
python examples/rkllm/rk3588/reproduce.py --model models/Qwen2.5-0.5B-Instruct --out build/qwen-rk3588
```

脚本将预检、HF FP32 参考、W8A8 两档编译、逐 token 评估、模型与数据指纹检查、装配、校验串在一起。参数为 RK3588、3 核、512 token、混合比例 0 与 0.5。只把 12 条校准问答交给量化器，另用 24 条留出问答验收。门槛为困惑度不高于 60，首选 token 一致率至少 90%。命令输出逐步显示实际调用的 CLI 参数。

- `experiment/L00`、`experiment/L01` 保留各阶段的产物和分数，`audit.json` 包含复核摘要。
- `rk3588/model.rkllm` 是已通过 PC 验收的 L01。待核验目录可用相同命令追加 `--verify` 复算，无需 Docker。
- 如需同时生成 `USB/rk3588.pyz`，首次转换命令追加 `--kit /path/to/bridge-rk3588-dual-0.17.0.tar`，或对已完成的实验使用下方命令。需要另行准备同版原始 TAR，工具会核对其摘要并保留许可证。脚本只接受该版固定配方和原始文件，其他实验请使用通用 [RKLLM 工作流](../../../docs/rkllm.md)。

```sh
python examples/rkllm/rk3588/build_usb.py --kit /path/to/bridge-rk3588-dual-0.17.0.tar --pc build/qwen-rk3588/rk3588 -o build/qwen-rk3588/USB
```

权重和第三方运行库不在上述 Python 脚本内。PC 验收结果与模拟记录均不能用于报告实板吞吐量或驱动状态。
