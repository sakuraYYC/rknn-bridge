# 在手写数字上检查 Qwen 选对了什么

「找到了有协同收益的分支」「降低了输出误差」「改善了识别效果」需要分别验证。这个实验把三种判断放在同一批小分类器上。它使用本地 Keras MNIST 归档和真实 Toolkit2 编译。已有的 [MNIST-12 原模型审计](mnist-audit.md)单独保留。

## 先看结果

从仓库根目录运行 `python -m examples.learning_mnist verify` 即可重算[第三轮学习验收](benchmarks/learning-mnist-update.json)和[18 张图的盲测汇总](benchmarks/learning-mnist.json)。离线重算只使用已保存的测量值与评分，不启动 Qwen、Docker 或开发板。完整复编步骤见下文。

**是否升级**　从公开的两轮数据重新训练，前两份 GGUF 的哈希和所有复测分数都与[最初实验](learning.md)一致。第二轮拒绝后仍启用第一版。第三轮加入真实手写数字分类器的量化记录，总计 578 个训练组合、464 个复测组合。训练区五折交叉验证选择的排序权重为 0.5。

| 第三轮复测 | 上一启用版首次命中 | 候选首次命中 | 平衡准确率变化 | 对数损失变化 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 累计 74 张图 | 34 | 37 | 79.63% → 80.76% | 0.5026 → 0.4979 | 通过 |
| 新增 18 张图 | 4 | 7 | 85.26% → 82.63% | 0.5338 → 0.5051 | 拒绝 |

候选首次命中更多，但在新增组合中区分正负例的平衡准确率下降，触发拒绝。下面的独立盲测使用通过验收的**第一版**。它在另 18 个模型的验证集上选首次双组，命中从敏感度策略的 6/18 变为 7/18，12 个模型改变了首选分支。

**分类是否受益**　以下变化均为敏感度策略 → 第一版 Qwen。RMSE 先对每个分类器计算，再对分类器取均值。新增错误以同一张图的浮点模型判对、量化后判错为准。

| 1,728 张独立图片 | 盲测平均 RMSE | 分类正确张数 | 相对浮点新增错误 | 与敏感度相比纠正 / 新错 |
| --- | ---: | ---: | ---: | ---: |
| 首次双组 | 0.018632 → 0.018718 | 1,278 → 1,280 | 21 → 22 | 16 / 14 |
| 验证 RMSE 最小 | 0.018640 → 0.018687 | 1,277 → 1,278 | 21 → 23 | 13 / 12 |

浮点模型共判对 1,287 张。按首选双组比较，普通组 9 个图的平均 RMSE 从 0.007909 降到 0.006786，压力组 9 个图从 0.029355 升到 0.030650。两组方向相反。第 59 号图的双组命中了验证集收益目标，盲测却比敏感度多错 4 张。这个小样本实验不支持普遍提升分类精度或降低误差的结论，也没有测试板上速度。

## 先冻结实验方案

1. 首先核对原始 [Keras MNIST 归档](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) 的 SHA-256。沿用 MNIST-12 审计的种子 2026，从训练集排列中排除原先的 640 张图，再排除与它们、官方测试集及本次已选样本像素相同的图片。官方测试集只参与像素去重，不读它的标签。
2. 取 57,600 张互不相同的图片，分给 72 个独立拟合的小分类器。每个模型用 640 张拟合分类器，32 张校准，32 张选量化分支，另留 96 张。学习模型不接触这些图片的像素和标签。只对最后的 18 个分类器生成盲测清单，共 1,728 张。
3. 每个模型用 128 维固定随机 ReLU 特征及岭回归输出层。按序轮换单隐层、双隐层、双路相加三种结构。每三张图为一组，通道缩放依次取 `1、8、1、16、1、32`。非 1 时在下一层吸收缩放，构成可控量化压力。普通组与压力组各占一半。模型是同一批架构族的不同拟合实例，不能代表任意网络。
4. 0–35 号实验收集训练组合，36–53 号只供新增复测。每个图测 PTQ、所有单组和所有双组，共 612 次编译。36 张训练图有 228 对分支，37 个正例。18 张独立复测图有 114 对，19 个正例。两区只使用实测双组结果做标签。
5. 54–71 号只用于最后的迁移实验。每张图分别运行敏感度对照和一个已冻结的适配器。预算按结构为 5、6、7 次，恰好给一个双组机会。每个策略合计 108 次搜索编译。先冻结使用哪个组合，再按两条预设规则复编，对盲测输入计算 ONNX Runtime 与 RKNN 模拟器的误差和逐张分类结果。再次复用同一敏感度对照时会检查共同前缀。
6. 第一条规则直接使用首次双组，单独考察排序选择。第二条使用含 PTQ 和单组的全部试验中验证 RMSE 最小的配方，平局按试验编号。两条规则各对每个模型的两种策略做一次盲测复编，共 72 次。两条规则都只用于研究，实际部署仍按工作台的体积、门限和留出验收执行。

## 复现

从源码目录用已准备好的 Toolkit2 2.5.0 镜像、本机 Qwen、llama-server 和校验过的本地 MNIST 文件运行。模型与图片均不随仓库分发。以下命令用 PowerShell 示意。先按[学习手册](learning.md)从空库运行 `bootstrap 1`、二分类训练、启用第一版、`bootstrap 2` 和第二次二分类训练，保留未通过的第二版记录。

```powershell
$store = 'learning-data'
$dataset = 'D:\datasets\mnist.npz'
$out = 'build\mnist-transfer'
python -m examples.learning_mnist collect --dataset $dataset -o $out
python -m examples.learning_mnist rank --dataset $dataset -o $out --store $store
$first = (rknn-bridge learn --store $store status | ConvertFrom-Json).active
$train = 0..35 | ForEach-Object { '{0}\digit-{1:D2}\search\study.json' -f $out, $_ }
$check = 36..53 | ForEach-Object { '{0}\digit-{1:D2}\search\study.json' -f $out, $_ }
rknn-bridge learn --store $store add --partition train @train
rknn-bridge learn --store $store add --partition check @check
rknn-bridge learn --store $store train
```

新候选必须先通过累计和新增复测。如果通过，可按 `learn activate` 启用，并在读取任何盲测结果前对该版再运行一次 `rank`。保留最初版本号，所有要比较的版本都必须先冻结。若训练退出码为 3，保留原版本，不能靠盲测改判。

```powershell
python -m examples.learning_mnist blind --dataset $dataset -o $out --version $first
python -m examples.learning_mnist summary -o $out --version $first
```

使用相同的实验目录对其他预先冻结的版本重复最后两条命令。`protocol.json` 固定划分，`frozen-*.json` 记录选择和配方哈希，`paired-*.json` 在本机保留逐张真值与预测，`summary-*.json` 只有数值摘要和指纹。重跑时会复用已完成的步骤，改变随机权重、输入或冻结配方会导致校验失败。请保持 NumPy、线性代数库和推理引擎环境一致。
