# 如何给混合精度搜索设预算、做复核

使用 Python 3.10 以上版本，在仓库根目录运行 `python -m pip install .`。查看已有实验只需 Python。实际编译使用本机 Linux Docker 引擎与 [Toolkit2 镜像](environments.md)。示例的目标芯片为 RK3588，数值来自开发机上的 Toolkit2 2.5.0 模拟器。

## 用两条命令开始

```console
python -m rknn_bridge tune-demo -o trial
python -m rknn_bridge review-study trial/search/study.json --require-confirmed --verify-model trial/search/recommended.rknn
```

第一条生成双输出模型、32 张合成图和 PTQ 基线，再进行选优和一次独立复核。输出目录必须是新目录。只准备文件时使用 `--prepare-only`，随后可以自己给 `tune` 设置约束。第二条重新排序，检查复核状态，核对实际 RKNN 文件长度和 SHA-256。重新编译后文件指纹可能变化，请使用**同一次运行**生成的记录与产物。

| 双输出实测 | 请求 FP16 的分支 | 灰度 RMSE | 边缘 RMSE | 字节数 |
| --- | --- | ---: | ---: | ---: |
| T00 | 无，PTQ | 0.340711 | 4.429647 | 31,108 |
| T01 | 边缘 | 0.340711 | 0 | 39,671 |
| T02 | 灰度 | 0.029594 | 4.429647 | 39,799 |
| T03 | 两者 | 0.029594 | 0 | 28,061 |

灰度上限 0.05，边缘上限 5。T02、T03 都达标，T03 文件更小。额外限制最多一个 FP16 分组时，只有 T02 达标。不能按高精度组数推断产物大小或 NPU 时延。[原始测量](../rknn_bridge/lab_study.json)

```console
python -m rknn_bridge review-study trial/search/study.json --max-fp16-groups 1
python -m rknn_bridge review-study trial/search/study.json --max-rmse luma/result=0.01
```

第一条为 `preview`，第二条没有达标方案，退出码 3。两条命令都不会修改产物。预览通过只代表已测的验证集数据可行，`--require-confirmed` 会拒绝预览。`--max-rmse` 可以重复，复算时按名称覆盖原值。

## 用自己的 ONNX

以下以尺寸和预处理已符合训练约定的单输入分类模型为例。先通过 `inspect` 确认输出名称，在命令中把 `logits` 替换为实际名称。阈值仅供示例，取值需结合输出的单位与下游任务。

```console
rknn-bridge inspect model.onnx
rknn-bridge dataset photos -o split --limit 200 --validation-count 40 --holdout-count 40 --dedup pixels --seed 42
rknn-bridge plan model.onnx --target rk3588 --dataset split/dataset.txt --quant-mode ptq --save-recipe ptq.json
rknn-bridge layers model.onnx --target rk3588 --dataset split/dataset.txt
rknn-bridge tune ptq.json --validation split/validation.txt --holdout split/holdout.txt --budget 8 --max-fp16-groups 2 --max-rmse logits=0.02 -o run01
```

- `dataset` 去重后先分出验证和留出样本，再取至多 200 张校准图。默认按文件字节去重，`--dedup pixels` 比较 8 位 RGB 像素。多输入请自己准备清单，每行按模型输入顺序列出一组文件。不同帧、同一人的多张照片、不同裁剪等关联样本仍需按来源隔离。
- `tune` 仅接受支持混合量化的 Toolkit2 平台及带校准集的 PTQ 配方。按 SDK 优化后的层名分组，跳过共同目录，按第一个不同的路径段划分。要限定候选，用 `--group "head/cls/*" --group "head/box/*"`。分组不可重叠，最多 512 组，候选命名以 `layers` 结果为准。选组代表请求 FP16，融合后的算子精度以 SDK 日志为准。
- 可用 `--max-bytes` 限制文件字节数，`--max-fp16-groups 0` 仅允许 PTQ。输入图片默认不缩放。显式加 `--resize` 允许主机做双线性拉伸，请确保 SDK 校准过程与部署侧一致。特殊预处理、深度图和不明确的布局建议使用准备好的 NPY。
- 使用 `--quant-mode auto-hybrid` 可直接运行 SDK 内置自动混合量化，适用于本项目已验证导出的 RK3562、RK3566、RK3568、RK3576、RK3588 和 RV1126B。对应 `build(auto_hybrid=True)`、W8A8 和 SDK 默认阈值。`--quant-mode auto` 只根据校准清单是否存在选择 PTQ 或不量化。[Toolkit2 Python API 参考](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/CN/03_RKNN2_Toolkit_Python_API参考_V2.5.0.pdf)

## 搜索怎样分配预算

0.11.0 可选[本地多底座排序](local-models.md)。仅在 PTQ 与所有单组完成之后生效一次，随后继续执行原策略。CLI 显式传入 `--learning-store`，工作台可在「搜索策略」中选「仅按敏感度搜索（对照）」跳过本机适配器。分支数上限、总预算以及独立复编与留出验收保持不变。

1. **检查数据。** 主机按给定输入顺序、布局、形状和类型转换为连续数组，对归一化前的张量字节计算 SHA-256。校准、选优、留出之间出现相同整组输入，或选优、留出各自内部重复，都会在启动 SDK 前报错。这里能识别相同数据用不同图片格式或 NPY 保存的情况。
2. **筛选单组。** 每次搜索默认最多编译 8 次，可设 2 到 128 次。带留出集时最少 3 次，并预留最后一次复核。先测 PTQ，再按候选顺序测单组。编译失败也会消耗一次尝试。候选阶段共用一次 SDK 混合量化校准，每个方案新建 SDK 实例并重置选层配置。预算很小可能连单组也测不完。
3. **扩展组合。** 优先从最大相对超限量较小的已测分组扩展，再比较超限量总和。默认 `--strategy sensitivity` 在父方案仍超限的输出上，计算各单组相对 PTQ 的 RMSE **变化幅度**，优先试影响大的组合。对输出 i 的贡献为 `abs(E_single[i] - E_PTQ[i]) / max(E_PTQ[i], limit[i])`，分母为零时用 1。多个超限输出的贡献相加。`--strategy greedy` 直接按单组达标程度扩展。两种策略都跳过重复组合，组数上限在扩展时生效。
4. **按实际结果选择。** 对文件字节数、请求高精度组数以及每个输出的 RMSE 计算 Pareto 前沿。某候选的每个指标都不比另一方案好，且至少一项更差时，后者支配它。选择满足所有约束且文件最小的实测方案，同体积再按相对误差和组数等排序。没找到可行方案时列出最近项及未满足的约束。预算有限时没有全局最优保证。
5. **固定配方再复核。** 搜索容器只能访问校准和选优数据。第二个容器按已选配方重新编译，在同一构建上重测选优集和留出集。任一超限即驳回，禁止用这批留出数据改选其他方案。若看到复核结果后继续调参，下次应换未见数据。[独立测试集的用途](https://scikit-learn.org/stable/modules/cross_validation.html)

| `study.json` 状态 | 代表什么 | 推荐文件 |
| --- | --- | --- |
| `confirmed` | 重新编译后两份数据均通过 | 有 |
| `validation_only` | 未提供留出集，选优集达标 | 有，严格验收拒绝 |
| `no_match` | 已测方案均不满足约束 | 无 |
| `rejected` | 选优通过，重新编译后未通过全部复核 | 无 |
| `preview` | 约束变化后存在可行方案 | 只预览，不生成新文件 |

仅在实际搜索时写出新目录。`T00.json` 等是各次尝试的配方，`validation.json` 用于核对入选或最近方案与 PTQ 的输出，复核时另有 `holdout.json`。有推荐时才写 `recommended.json` 和 `recommended.rknn`。`study.json` 省去主机路径，仍包含用户的层名、输出名和指纹。评估报告和配方可能含路径，分享前请检查。离线复算能检查内部一致性，无法独立证明一份外部报告的真实性。

## 用负例测试验收逻辑

在已经生成的 `trial` 上，调换两份合成清单，把阈值刻意设在两次测量之间。这是为触发失败分支设计的回归用例，使用过的数据不能再用于独立性能声明。

```console
rknn-bridge tune trial/ptq.json --validation trial/splits/holdout.txt --holdout trial/splits/validation.txt --budget 5 --max-rmse luma/result=0.02935 --max-rmse edges=5 -o rejected
rknn-bridge case-note rejected/study.json --name Cedar17 -o notes/Cedar17.case.md
rknn-bridge ask "Cedar17 为什么没有推荐模型？" --knowledge-dir notes
```

第一条预期返回 3。T03 验证误差 0.029109，留出误差 0.029594，记录驳回原因，目录中没有推荐模型。后两条把此次问题保存为脱敏案例并检索，接入 Qwen 时可加 `--model qwen3:8b`。

## 标签和自动验收

`evaluate` 根据配方重新编译，对同一批原始输入计算 ONNX Runtime 和 Toolkit2 模拟器输出。可在独立分类测试集上增加 `--class-labels labels.json`。标签是从零开始的整数，键与测试清单逐行一致。多输入时用单个空格连接同一行各输入的路径。单样本输出须为类别向量，如 `[1,C]`。

```json
{
  "schema_version": 1,
  "output": "logits",
  "labels": {"test/0001.npy": 5, "test/0002.npy": 0}
}
```

```console
rknn-bridge evaluate run01/recommended.json --against ptq.json --validation test.txt --class-labels labels.json -o report.json
rknn-bridge check-report report.json --min-top1 0.90 --max-top1-drop 0.02 --max-regressions 2 --require-tensor-disjoint
```

`--min-top1` 为绝对准确率下限，`--max-top1-drop` 比较 ONNX，0.02 代表 2 个百分点。`--max-regressions` 限制原本正确、现在错误的样本数，有对照时比较基线，否则比较 ONNX。报告用第 1 组起算的编号区分预测变化、纠正、新增错误。验收从逐例标签和预测复算，不信任预填的汇总准确率。`--require-tensor-disjoint` 检查校准与本次测试的张量重叠，缺少张量证据也会报错。测试集与训练、选优及留出集的隔离仍由数据准备流程负责。

### 总分不变时排查退化

`check-report` 支持 `--min-recall 5=0.98`、`--max-recall-drop 5=0.001` 和 `--max-abs logits=5`。前两项按真实标签分组，分别限制当前召回率、相对 ONNX 的召回率降幅。未出现的类别会报错。最后一项限制该输出单个元素的最大绝对误差。逐输出的 `squared_error_peak` 记录平方误差贡献最高的样本和占比。可用 [MNIST-12 脚本](mnist-audit.md)复现总分通过、类别 5 退化、留出集 RMSE 超限的实例。

## 重做八档实验

```console
python -m pip install ".[benchmark]"
python examples/digits.py --run --stress --compare-sdk -o digits32
python examples/scale_sweep.py -o scales
python examples/scale_sweep.py -o scales --verify-only
rknn-bridge review-study scales/scale-16/space/study.json --compare-strategies 5
python examples/equalize_sweep.py scales -o balanced
python examples/equalize_sweep.py scales -o balanced --verify-only
```

第一份脚本可用 `--scale 16` 代替 `--stress`，后者等价于放大 32 倍。第二份脚本在同一个数据划分上完成全部 8 档。每档使用 5 次预算选优、1 次额外编译复核，另行评估 PTQ、厂商自动混合量化及选中方案。之后单独穷举 7 种组合，仅用验证集回放两种策略，比较相同预算下的首个可行方案。`--verify-only` 仅检查已有数据和产物，`--resume` 可复用已完成的目录。策略回放拒绝缺失组合、编译失败或更改约束的记录。

最后两行加入[改写权重的均衡后 PTQ 对照](equalization.md)，输出的 `balanced/sweep.json` 与工作台四方案数据结构相同。这一对照单独验证，不参与原始三种配置的筛选。

[实验设计、结果全表与局限](showcase.md) · [实现代码](../rknn_bridge/search.py) · [SDK 编译循环](../rknn_bridge/sdk_tune.py) · [实测数据](../rknn_bridge/lab_digits.json)
