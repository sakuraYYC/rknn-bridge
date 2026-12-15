# 三个模型的 Top-1 都是 98.90%，该通过验收吗？

在工作台打开“量化报告”里的“MNIST · 1 万张”。先找出退化的类别，再点“查看 CNN 留出复核”。[测试结果和全部候选](../rknn_bridge/lab_mnist.json)随包提供，可离线查看。默认端口下也能直接打开[逐类结果](http://127.0.0.1:8765/#mnist)和[留出复核](http://127.0.0.1:8765/#mnist-study)。

![MNIST-12 的逐类召回率、首个新增错误和量化误差](lab-mnist.png)

## 测了什么

取 [ONNX Model Zoo 的 MNIST-12](https://github.com/onnx/models/blob/main/validated/vision/classification/mnist/README.md) 原始浮点 CNN。每张黑底白字的灰度图除以 255，转换成形状为 `[1,1,28,28]` 的 float32 张量。对比 ONNX Runtime CPU、RKNN-Toolkit2 2.5.0 的 PTQ 和 SDK 自动混合量化。两种量化配方均以 RK3588 为目标，在 PC 模拟器测量，保持原始权重，未对内部通道人为放大。

[复现脚本](../examples/mnist_audit.py)按固定种子 2026 打乱 MNIST 的训练部分，取 128 张校准、256 张选优、256 张独立复核。三份数据仅用于量化过程。原 CNN 的训练可能见过这些图。另取官方测试部分全部 10,000 张，仅用于比较事先选定的两个对照。对四份数据的 10,640 张灰度图逐张校验指纹，未发现相同输入。每次运行都使用相同的权重、划分和标签。

### 第一关，按误差和体积选择模型

用校准集上的 ONNX logits 均方根 8.806342 的 1% 作为示例误差上限，在测量候选前固定为 **0.0880634192**。这个阈值用于演示如何把误差预算与输出量级关联，实际部署要根据任务容忍度确定。

8 个 SDK 分组，允许至多 2 组 FP16，共有 37 种可选组合。预算为 13 次搜索与 1 次独立复核。13 个实测候选的验证 RMSE 都达标，最小的 T00 是 49,298 字节的普通 PTQ。新容器重新编译后，验证 RMSE 为 0.087008，留出 RMSE 为 **0.169797**，超过上限。系统拒绝推荐并保留记录，未改选其他候选。没有实测留出结果的方案不能视为通过或失败。

留出集第 96 组贡献该输出平方误差总和的 **32.92%**。模拟器按输出分块累加平方误差，只保留当前样本、历史最大样本和总量。最大误差变化时用同一比例重标定三者。每个输出额外使用常量空间。即使最大的单样本 MAE 与最大的平方误差落在不同样本上，也能分别定位。该占比衡量误差的集中程度，无法单独判定误差成因。

### 追踪第 96 组

冻结候选后，`attribute` 只把第 96 组作为验证输入传入每一次对照，校准集保持不变。先重放原候选，再分别切换 8 个 SDK 分组，最后恢复原配置复测。基线、8 次干预和恢复共 10 次诊断编译，在原搜索结束后另计，不参与选优。已有 FP16 组的干预方向是取消高精度，其余组为开启高精度。

该样本平方误差为 24.29979，除以留出集总量 73.80733 得到 32.92%。把 `Plus214_Output_0_int8` 一组改为 FP16 后，该样本平方误差下降约 **0.2160%**。把 `Plus112_Output_0` 改为 FP16 时反而上升约 **0.3360%**。另外六组无变化。单次干预受层间交互影响，不能相加。其余 255 组未重跑，原结论保留。现有证据不能说明某一层造成了 32.92% 的总误差。

```console
python -m rknn_bridge attribute build/mnist/search/study.json --holdout build/mnist/hold.txt -o build/mnist/search/attribution.json
python -m rknn_bridge voice-lab --library build/mnist
python -m rknn_bridge ask "这个样本误差主要来自哪一层？" --record mnist
```

也可在下方审计脚本的 `--run` 后直接加 `--attribute`。示例运行 `attribute` 与脚本自动运行二选一。工作台从同一张表生成证据，模型只能选择工具。修改答案中的层名、变化比例或原始实验指纹都会令回放校验失败。

### 第二关，按标签排查分数掩盖的退化

两个固定配方在 10,000 张测试图上预测类别逐例相同，logits RMSE 均为 0.110817。ONNX、PTQ、SDK 自动混合各答对 9,890 张。相对 ONNX，有 4 个预测变化。

| 测试行号，从 1 起 | 真值 | ONNX | 两种量化方案 | 变化 |
| ---: | ---: | ---: | ---: | --- |
| 3559 | 5 | 5 | 0 | 新错 |
| 4202 | 1 | 7 | 1 | 纠正 |
| 6174 | 9 | 8 | 9 | 纠正 |
| 6561 | 9 | 9 | 5 | 新错 |

数字 5 的召回率从 886/892 变为 885/892，下降约 0.112 个百分点。数字 9 的召回率保持 986/1009，同时有一次纠正和一次退化。这里记录配对样本的实际变化，没有证据声称模型整体变好或变差。两个固定配方的测试结果不会更改第一关的驳回结论。

### 在 RK3588 上完整回放

把评估导出的 PTQ 和自动混合二进制分别装入实机，复用 10,000 份输入张量，按原行号、二进制 SHA-256 和端口逐项对账。输入从 ONNX 的 NCHW float32 转为运行时要求的 NHWC，模型输入端口为 INT8。两份配方在同一环境中的逐例预测相同。

| 指标 | PC 模拟器 | RK3588 |
| --- | --- | --- |
| 答对 | 9,890 / 10,000 | 9,891 / 10,000 |
| 相对浮点新增错误 | #3559、#6561 | #3559、#6561 |
| 相对浮点纠正 | #4202、#6174 | #620、#4202、#6174 |
| 最高分并列 | 6 张 | 7 张 |

唯一的跨端预测分歧出现在 **#620**，真值为 1，浮点预测为 8。模拟器将 8 排在 1 前面，两者分数分别为 8.970949 和 8.746675。板上二者同为 8.970949，按最小类别下标取 1。两个新增错例也都有并列，#3559 的 0 和 5 同分，#6561 的 5 和 9 同分。并列判断使用舍入前的数值。这些记录能解释类别如何选出，尚不能确定哪个算子造成了分数差异。

板端只开 `--max-new-errors 0` 即返回 3。额外启用 `--max-top1-ties 0` 时，两项检查都拒绝。并列数是诊断这份模型时引入的可选约束，未用于挑选配方。[全量复现命令](edge-workflow.md#7-按样本号核对模拟器与板端) · [逐例结果](../rknn_bridge/lab_board.csv)

![按样本号对照板端与模拟器分数，右侧展示本地 Qwen 选取的证据](lab-board.png)

## 在本机重做

准备 Python 3.10 以上、Linux Docker 引擎与 [Toolkit2 镜像](environments.md)。下载官方 [mnist-12.onnx](https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mnist/model/mnist-12.onnx) 和 [Keras mnist.npz](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) 到本地。MNIST 数据由 Yann LeCun 和 Corinna Cortes 提供，来源与散列见 [Keras 数据集说明](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py)。脚本会核对两个文件的 SHA-256。公开表保留测试行号、真值、预测和前两名分数，原始图像、输入张量和模型权重均保留在本机。

```console
python -m pip install ".[benchmark]"
python examples/mnist_audit.py --model mnist-12.onnx --dataset mnist.npz -o build/mnist --run
python -m rknn_bridge check-report build/mnist/test.json --require-tensor-disjoint --max-top1-drop 0
python -m rknn_bridge check-report build/mnist/test.json --max-recall-drop 5=0
python -m rknn_bridge review-study build/mnist/search/study.json --require-confirmed
```

使用新输出目录。省略 `--run` 只准备样本和配方。运行脚本的退出码反映实验是否执行完成。最后三条独立验收命令在本次环境中分别返回 **0、3、3**。召回率检查是观察实测结果后增加的回归示例。测试集不会参与编译候选筛选。

- `--max-top1-drop` 和 `--max-recall-drop` 均以 ONNX 为参照。`--min-recall 5=0.99` 只检查当前类别召回率。类别按真实标签分组，以 0 为起点。规则可重复，不接受测试集中未出现的类别。
- `--max-regressions` 有基线时与基线比较，两个量化配方预测相同，因此限制为 0 仍会通过。`python -m rknn_bridge check-report build/mnist/test.json --max-new-errors 0` 始终对照浮点 ONNX，本次返回 3。查看 `classification.predictions` 和 `classification.new_errors.pairs` 可定位编号与混淆对。
- `--max-abs Plus214_Output_0=5` 限制整个输出的单元素最大绝对误差。这批测试的实测最大值约 6.46。每个输出的 `squared_error_peak` 包含平方误差占比最高的样本行号与占比，所有误差为零时占比记为零。报告的分类数据按原始预测复算，张量误差仍依赖实测报告。

## 用本地模型查证

```console
python -m rknn_bridge case-note build/mnist/test.json --report --name MnistTest12 -o local-knowledge/MnistTest12.case.md
python -m rknn_bridge ask "@{MnistTest12} 类别 5 有哪些新增错误？" --knowledge-dir local-knowledge --model qwen3:8b --require-llm -o rknn-answer-mnist.json
python -m rknn_bridge check-answer rknn-answer-mnist.json --knowledge-dir local-knowledge --question "@{MnistTest12} 类别 5 有哪些新增错误？" --require-llm
```

也可直接在内置报告里下载案例。把 `.case.md` 单独放入本地资料目录，重启工作台后选择“本地知识库”。`MnistTest12` 是两个对照的带标签评估，`MNIST12` 是脚本写出的独立复核案例。两个名字对应不同数据，只有导入相应案例才可检索。

[离线问答与证据校验](offline-qa.md) · [混合精度排查](showcase.md) · [量化搜索算法](precision-search.md)
