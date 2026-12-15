# 先均衡 ReLU 两侧的权重，再编译 PTQ

一个分支的数值范围远大于其他分支时，可以增加几层的精度，也可以先检查相邻权重能否重新缩放。`equalize` 只对结构满足条件的局部层对调整权重。输出是独立的新 ONNX 和复核记录。若模型权重必须保持原样，请直接用[混合精度搜索](precision-search.md)。

## 复现实验

仓库根目录下安装依赖。生成示例、均衡及浮点复核都只用 CPU。实际 PTQ 编译和量化评估还需要本机 Linux Docker 与 Toolkit2。

```console
python -m pip install ".[benchmark]"
python examples/digits.py --stress -o digits
python -m rknn_bridge equalize digits/digits.onnx --validation digits/validation.txt -o balanced
python -m rknn_bridge convert balanced/equalized.onnx --target rk3588 --dataset digits/dataset.txt --quant-mode ptq --save-recipe balanced/ptq.json -o balanced/ptq.rknn
python -m rknn_bridge evaluate balanced/ptq.json --validation digits/validation.txt --original-onnx digits/digits.onnx -o balanced/drift.json
python -m rknn_bridge evaluate balanced/ptq.json --validation digits/test.txt --class-labels digits/labels.json -o balanced/report.json
python -m rknn_bridge check-report balanced/report.json --require-tensor-disjoint --min-top1 0.90
```

使用自己的静态模型时只需安装 `python -m pip install ".[equalize]"`。验证清单使用原始 ONNX 所需的轴序和数据类型，一行一组输入，路径相对清单目录。图片按 0 到 255 读取，只有显式使用 `--resize` 才允许双线性拉伸。若训练时做过归一化或特殊预处理，请提供**已经符合浮点模型输入约定**的 NPY 数组。此步骤没有读取 SDK 配方中的均值或标准差。输出目录必须是新目录。

## 拆开浮点改写与量化误差

`--original-onnx` 让 `evaluate` 在调用 SDK 前，先由 ONNX Runtime CPU 对照原图和配方里的新图。所有端口逐个样本检查。超过 1e-5、非有限、形状或类型不匹配时整次中止。后端重放同一组已准备的验证输入，在 `drift` 留下三个对照。32 倍压力模型的 128 组输入共有 1,280 个 logits。

| 字段 | 被测输出 | 参考输出 | RMSE | 最大绝对误差 |
| --- | --- | --- | ---: | ---: |
| `float` | 均衡后 ONNX | 原始 ONNX | 0 | 0 |
| `quantization` | 均衡后 PTQ | 均衡后 ONNX | 0.009501618 | 0.18251133 |
| `end_to_end` | 均衡后 PTQ | 原始 ONNX | 0.009501618 | 0.18251133 |

由于本次浮点漂移为零，可以将这次端到端误差归于量化路径。一般情况下三项须分别复算，不能直接加减 RMSE。测试故意恢复第二个 Gemm 的原权重，模拟漏吸收缩放，命令返回 1，SDK 未启动。配套的 `equalization.json` 还会用于拦截验证后被改动的 `equalized.onnx`。

### 用同一份报告复核

将[脱敏的 32 倍实测报告](benchmarks/drift-32.json)拖入工作台的「量化报告」，查看每个输出的三项误差，或直接运行以下命令。样本路径已移除。

```console
python -m rknn_bridge check-report docs/benchmarks/drift-32.json --max-rmse logits=0.01 --max-end-to-end-rmse logits=0.01 --require-tensor-disjoint
python -m rknn_bridge ask "均衡本身贡献了多少误差？" --report docs/benchmarks/drift-32.json -o drift-answer.json
python -m rknn_bridge check-answer drift-answer.json --report docs/benchmarks/drift-32.json --question "均衡本身贡献了多少误差？" --expect-operation drift
```

`--max-rmse` 检查量化漂移，`--max-end-to-end-rmse` 检查最终输出相对原始模型的误差。将后者收紧到 0.009 即返回 3。带漂移记录的报告还会校验两次浮点对照均未超过固定上限，并检查样本指纹、输出、元素数、指标范围以及每种误差的三角不等式。结构或数值自相矛盾时拒绝导入，命令返回 1。离线检查只能发现记录内部矛盾。要对照模型本身仍须保留原图、均衡后的图和验证输入，重新执行 `evaluate`。

如果在工作台选了多输出报告中的单个输出，离线复核时加 `--report-output 输出名`。用 `--report` 也可查询分类报告中的错例身份。只要原报告和问题一致，复核下载的 JSON 不会再次调用 Qwen。

## 原理和实现边界

跨层权重均衡参考 Nagel 等人关于 [Data-Free Quantization 的论文](https://openaccess.thecvf.com/content_ICCV_2019/papers/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.pdf#page=3)。本项目选择有界的 2 的整数次幂，避免任意实数乘除引入的额外舍入。未实现论文中的其他偏置校正步骤。

给定某个隐藏通道，前一层输出通道权重绝对值最大值为 `p`，后一层对应输入通道的权重绝对值最大值为 `q`。当两者均大于零时，计算以下指数和比例。

```text
k = clip(round((log2(q) - log2(p)) / 2), -12, 12)
s = 2^k
W1[channel, ...] *= s
b1[channel]      *= s
W2[:, channel, ...] /= s
```

这是按通道语义写的伪代码，矩阵真实存储的轴取决于 `transB`。由于正数 `s` 满足 `ReLU(s·x) = s·ReLU(x)`，第二层的倒数缩放抵消第一层的缩放。两侧权重至少有一侧范围为 0 时，该通道不调整。连续多层按图顺序处理，每对读取前一对更新后的权重。算法不使用校准数据或测试标签选比例。

- 可处理同类卷积之间或两个矩阵运算之间的标准 ReLU。卷积仅限 `group=1`，矩阵权重仅限二维，`Gemm` 的 `transA` 必须为 0。遵循 ONNX 的 [Conv 权重排列](https://onnx.ai/onnx/operators/onnx__Conv.html)、[Gemm 转置约定](https://onnx.ai/onnx/operators/onnx__Gemm.html)、[MatMul 语义](https://onnx.ai/onnx/operators/onnx__MatMul.html)和 [Relu 定义](https://onnx.ai/onnx/operators/onnx__Relu.html)。
- 只允许私有、非空、有限的 float32 常量参数。前层偏置可省略，存在时须逐输出通道一一对应。遇到多处共用的权重、分支或作为图输出的中间激活、动态参数、复杂偏置广播等会跳过该对。子图、自定义域、本地函数、训练图、稀疏或外部权重不进入处理流程。
- 缩放后的每个参数必须能反向缩放还原原值，防止溢出和下溢。无可调整层对时保留原文件并返回原因。所有验证行的每个输出端口都必须有限，最大绝对误差不得超过固定上限 1e-5。
- `equalization.json` 记录原图和新图 SHA-256、输入签名、运行时版本、每对调整通道数、零范围数、指数直方图和跳过的层。此处相等只适用于验证样本。其他输入、图优化、量化或设备执行仍可能有差异。均衡后需要重新校准、编译和评估。

## 八档复核

完成[原始八档实验](precision-search.md#重做八档实验)后运行以下两行。第一行新建目录，第二行复查图变换、实测文件和 CPU 输出，无需 Docker。

```console
python examples/equalize_sweep.py scales -o balanced-scales
python examples/equalize_sweep.py scales -o balanced-scales --verify-only
```

[对照脚本](../examples/equalize_sweep.py)逐档核对源模型、原始搜索结果、样本签名和分类标签。每档对比 96 组校准、128 组选优、128 组留出和 245 组测试样本，共 597 组浮点输出。八个原始模型存在有意构造的 2 的幂缩放，均衡后生成字节相同的 ONNX。确认输入和标签相同后，复用一份均衡后 PTQ 对照，分别在验证、留出和测试集上评估。这里的八行共用一份对照结果。若改图结果、数据或标签不同，脚本中止复用。

| 倍率 | 原 PTQ 答对 | 均衡后答对 | 纠正 | 新增错误 | 新增错误样本行号 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1× | 235 | 235 | 0 | 0 | — |
| 2× | 234 | 235 | 1 | 0 | — |
| 4× | 236 | 235 | 0 | 1 | 185 |
| 8× | 235 | 235 | 1 | 1 | 204 |
| 16× | 232 | 235 | 4 | 1 | 204 |
| 32× | 227 | 235 | 8 | 0 | — |
| 64× | 192 | 235 | 46 | 3 | 65、185、240 |
| 128× | 118 | 235 | 117 | 0 | — |

**如何做选择**　32× 下搜索与均衡后 PTQ 都答对 235/245，均衡后文件为 46,981 字节，比搜索方案小 4,659 字节。两者验证 RMSE 分别为 0.006353 与 0.009502，留出 RMSE 分别为 0.001911 与 0.007431。当体积和分类指标都满足时，还要检查逐例退化。8× 时均衡前后总分相同，第 204 例却退化了。

上述均衡对照是在观察原有压力结果后追加的探索实验。样本在搜索阶段互相隔离，追加分析重复使用了原测试集。这里没有新的盲测结论。`evaluate --against` 继续要求同一份 ONNX，跨图的对比由上述专用脚本独立校验。结果来自 RK3588 的 PC 模拟器，跨层均衡在真实部署模型上的收益需要另行测量。

[均衡代码](../rknn_bridge/equalize.py) · [边界测试](../tests/test_equalize.py) · [原始四方案数据](../rknn_bridge/lab_digits.json) · [混合精度排查](showcase.md)
