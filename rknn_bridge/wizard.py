"""Terminal workflow with a native multi-file picker for calibration images."""

from pathlib import Path

from .dataset import choose_images, create_dataset
from .inspect_model import inspect_model
from .plan import make_plan
from .profiles import canonical_target
from .recipe import save_recipe
from .quantization import available_algorithms, available_dtypes, available_granularities, available_modes
from .runner import convert, list_layers
from .worker import resolve_layers


def choose(label, choices):
    """Each choice is a (value, display text) pair. Enter selects the first."""
    if len(choices) == 1:
        print(f"{label}：{choices[0][1]}")
        return choices[0][0]
    print(label)
    for index, (_, display) in enumerate(choices, 1):
        print(f"  {index}. {display}")
    while True:
        answer = input("输入编号 [1]：").strip() or "1"
        if answer.isascii() and answer.isdecimal() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1][0]
        print(f"请输入 1 到 {len(choices)} 之间的编号。")


def choose_setting(label, values):
    return choose(label, [(None, "使用 SDK 默认值")] + [(v, v) for v in values]) if values else None


def choose_dataset(model, inputs):
    if len(inputs) > 1:
        names = "、".join(tensor["name"] for tensor in inputs)
        print(f"多输入模型需要每行配对的校准清单，列顺序为 {names}。")
        return Path(input("校准清单路径：").strip().strip('"'))
    source = choose("校准数据来源", [("files", "打开窗口，多选图片"), ("dir", "递归读取图片目录"),
                                      ("manifest", "使用已有校准清单")])
    if source == "manifest":
        return Path(input("校准清单路径：").strip().strip('"'))
    if source == "files":
        sources = choose_images()
        if not sources:
            raise ValueError("已取消选择图片。")
    else:
        directory = input("图片目录：").strip().strip('"')
        if not directory:
            raise ValueError("请指定图片目录。")
        sources = [Path(directory)]
    default = model.with_suffix(".calibration")
    directory = input(f"保存到新目录 [{default}]：").strip().strip('"')
    manifest = create_dataset(sources, Path(directory) if directory else default)
    print(f"可复用的校准清单：{manifest}")
    return manifest


def choose_layers(result):
    layers = result["layers"]
    if not layers:
        raise ValueError("SDK 没有给出可选层。可以用 ptq 对整个模型量化。")
    precision = result["precision"]
    directions = [("hybrid_layers", f"选中层使用 {precision}，其余候选层沿用基础量化")]
    if len(layers) > 1:
        directions.append(("quantize_layers", f"选中层沿用基础量化，其余候选层使用 {precision}"))
    selection = choose("选择哪些分支", directions)
    for i, layer in enumerate(layers, 1):
        print(f"  {i}. {layer}")
    while True:
        selected = []
        try:
            for token in input("输入层编号、范围或检测头名称前缀，如 1,3-5 或 /head/cls/*：").split(","):
                token = token.strip()
                if token.endswith("*"):
                    selected.extend(resolve_layers([token], layers))
                    continue
                start, sep, finish = token.partition("-")
                first, last = int(start), int(finish) if sep else int(start)
                if not 1 <= first <= last <= len(layers):
                    raise ValueError
                selected.extend(layers[first - 1:last])
        except ValueError:
            print("请填写有效编号、范围，或能匹配候选层的非空前缀。")
            continue
        selected = list(dict.fromkeys(selected))
        if selection == "quantize_layers" and len(selected) == len(layers):
            print("全部使用基础精度请选 PTQ；混合量化至少需要一个高精度候选层。")
            continue
        return selection, selected


def quantize(args):
    target = canonical_target(args.target or input("目标芯片（如 rk3588）：").strip())
    modes = [m for m in available_modes(target) if m in {"ptq", "hybrid", "auto-hybrid"}]
    info = inspect_model(args.model)
    dataset = args.dataset or choose_dataset(args.model, info["inputs"])
    labels = {"ptq": "全模型训练后量化（PTQ）", "hybrid": "混合量化，按层选择精度",
              "auto-hybrid": "Toolkit2 内置自动混合量化（W8A8，SDK 默认阈值）"}
    mode = choose("量化方式", [(m, labels[m]) for m in modes])
    dtype = choose_setting("基础量化类型", available_dtypes(target, mode))
    algorithm = choose_setting("校准算法", available_algorithms(target, dtype))
    granularity = choose_setting("量化粒度", available_granularities(target))
    plan, samples = make_plan(args.model, target, args.shape, dataset, args.mean, args.std,
                              mode=mode, algorithm=algorithm, granularity=granularity, dtype=dtype)
    output = args.output or args.model.with_suffix(f".{target}.{mode}.rknn")
    if output.exists():
        raise FileExistsError(f"输出已存在，请用 -o 指定新路径：{output}")
    print(f"{target} · {plan['family']} {plan['version']} · {len(samples)} 组校准样本")
    for note in plan.get("notes", []):
        print(note)
    if mode == "hybrid":
        key, chosen = choose_layers(list_layers(plan, samples))
        plan[key] = chosen
        print("已选层：" + "、".join(chosen))
    if args.save_recipe:
        print(f"转换配置：{save_recipe(args.save_recipe, plan, dataset)}")
    print(convert(plan, samples, output))
