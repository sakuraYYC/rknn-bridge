"""Translate ONNX metadata and deployment choices into a compiler job."""

import json
import sys
from pathlib import Path

from .inspect_model import inspect_model
from .profiles import INT8_ONLY, canonical_target, get_profile
from .quantization import apply_quantization


def parse_shapes(values):
    overrides = {}
    for value in values:
        name, separator, dimensions = value.rpartition("=")
        if not separator or not name or name in overrides:
            raise ValueError(f"请按 --shape 输入名=1,3,224,224 指定，每个输入限一次：{value}")
        try:
            dims = [int(d) for d in dimensions.split(",")]
        except ValueError as exc:
            raise ValueError(f"{name} 的维度需要填写整数：{dimensions}") from exc
        if any(dim <= 0 for dim in dims):
            raise ValueError(f"{name} 的维度必须大于零。")
        overrides[name] = dims
    return overrides


def _collapse_extended_path(path):
    """Windows verbatim paths do not accept '..', even after resolve() on Python 3.10."""
    if not path.drive.startswith("\\\\?\\") or ".." not in path.parts:
        return path
    # Preserve the drive or UNC share anchor and do not change POSIX symlink traversal.
    result = type(path)(path.anchor)
    for part in path.parts[1:]:
        result = result.parent if part == ".." else result / part
    return result


def read_dataset(path, input_count):
    """One whitespace-separated sample per graph input, one example per line."""
    path = _collapse_extended_path(Path(path))
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != input_count:
            raise ValueError(f"{path} 第 {line_no} 行应有 {input_count} 个样本路径，按输入顺序排列。")
        samples = [_collapse_extended_path(path.parent / field).resolve() for field in fields]
        for sample in samples:
            if not sample.is_file():
                raise ValueError(f"{path} 第 {line_no} 行的文件不存在：{sample}")
        rows.append(samples)
    if not rows:
        raise ValueError(f"校准清单为空：{path}")
    return rows


def normalization(raw, inputs, positive):
    values = json.loads(raw)
    if not isinstance(values, list) or len(values) != len(inputs):
        raise ValueError("归一化参数按 ONNX 输入顺序排列，每个输入对应一个数值列表。")
    for row, tensor in zip(values, inputs, strict=True):
        if tensor["layout"] == "NHWC":
            raise ValueError(f"{tensor['name']} 是 NHWC 源输入。请在模型图中完成逐通道归一化，"
                             "或在校准和部署时以相同方式预处理，然后省略 --mean 和 --std。")
        if not isinstance(row, list) or not row:
            raise ValueError("每个输入的归一化参数须为非空数组。")
        if any(type(v) not in (float, int) or not abs(v) <= sys.float_info.max or (positive and v <= 0)
               for v in row):
            raise ValueError("均值必须有限，标准差必须为有限正数。")
        if tensor["layout"] == "NCHW":
            if len(row) != tensor["shape"][1]:
                raise ValueError(f"{tensor['name']} 的归一化参数需要与通道数一致。")
    return values


def resolve_inputs(declared, profile, shapes):
    """Use the same shape and shared-symbol checks before preparing data or compiling."""
    inputs = [dict(port) for port in declared]
    if not inputs:
        raise ValueError("模型没有可供转换的图输入。")
    overrides = parse_shapes(shapes)
    unknown = overrides.keys() - {tensor["name"] for tensor in inputs}
    if unknown:
        raise ValueError(f"--shape 中的输入名不存在：{', '.join(sorted(unknown))}")
    symbols = {}
    for tensor in inputs:
        name, original = tensor["name"], tensor["shape"]
        if original is None or original == []:
            raise ValueError(f"{name} 需要具有已知秩且至少一维，请重新导出 ONNX。")
        if profile.family == "toolkit1" and any(not isinstance(d, int) for d in original):
            raise ValueError(f"Toolkit1 需要静态 ONNX，请用固定的 {name} 输入形状重新导出。")
        resolved = overrides.get(name, original)
        if len(resolved) != len(original):
            raise ValueError(f"{name} 的覆盖形状必须包含 {len(original)} 维。")
        for before, after in zip(original, resolved, strict=True):
            if not isinstance(after, int) or after <= 0:
                raise ValueError(f"{name} 的形状为 {original}，请用 --shape {name}=... 指定正整数尺寸。")
            if isinstance(before, int) and before != after:
                raise ValueError(f"{name} 的静态维度 {before} 与指定值 {after} 不符。")
            if isinstance(before, str) and symbols.setdefault(before, after) != after:
                raise ValueError(f"符号维度 {before} 在不同位置需要取同一值。")
        tensor["specialized"] = original != resolved
        tensor["shape"] = resolved
    return inputs


def make_plan(model, target, shapes, dataset, mean=None, std=None, *,
              mode="auto", algorithm=None, granularity=None, dtype=None, keep_layers=(), quantize_layers=()):
    target = canonical_target(target)
    profile = get_profile(target)
    info = inspect_model(model)
    if info["external_data"]:
        raise ValueError("当前转换入口需要单文件 ONNX，请将外部权重与计算图一起导出。")
    inputs = resolve_inputs(info["inputs"], profile, shapes)
    if dataset is None and target in INT8_ONLY:
        raise ValueError(f"{target} 在此转换路径需要量化，请用 --dataset 提供校准清单。")
    samples = read_dataset(Path(dataset), len(inputs)) if dataset is not None else []
    plan = {
        "model": str(Path(model).resolve()), "target": target,
        "family": profile.family, "version": profile.version, "image": profile.image,
        "inputs": inputs, "outputs": info["outputs"], "opsets": info["opsets"],
        "quantization": "calibrated" if samples else "none",
        "calibration_rows": len(samples),
    }
    if profile.family == "toolkit2" and any(tensor["layout"] == "NHWC" for tensor in inputs):
        plan["notes"] = [
            "检测到 NHWC 源输入。当前保留 ONNX 原始轴序。部署时请查询 RKNN 输入属性；"
            "对 Toolkit2 模拟器按原轴序传入数据的示例见 README 的 NHWC 说明。"
        ]
    if mean is not None:
        plan["mean_values"] = normalization(mean, inputs, False)
    if std is not None:
        plan["std_values"] = normalization(std, inputs, True)
    apply_quantization(plan, mode=mode, algorithm=algorithm, granularity=granularity, dtype=dtype)
    if info.get("preflight"):
        plan["preflight"] = info["preflight"]
    proof_path = Path(model).with_name("equalization.json")
    if Path(model).name == "equalized.onnx" and proof_path.is_file():
        from .equalize import MAX_FLOAT_DRIFT
        from .fingerprints import file_digest
        from .json_input import read_json
        receipt = read_json(proof_path)
        proof = receipt.get("verification", {}) if isinstance(receipt, dict) else {}
        measured = proof.get("max_abs_error") if isinstance(proof, dict) else None
        if (type(measured) not in (float, int) or not 0 <= measured <= MAX_FLOAT_DRIFT
                or proof.get("limit") != MAX_FLOAT_DRIFT or receipt.get("equalized_sha256") != file_digest(model)):
            raise ValueError("均衡模型已变更或浮点漂移证明无效，请重新生成均衡结果。")
    if info.get("adapted") or (Path(model).name == "adapted.onnx" and Path(model).with_name("patch.json").exists()):
        from .graph_patch import check_patch
        from .fingerprints import file_digest
        check_patch(plan)
        plan["patch_sha256"] = file_digest(Path(model).with_name("patch.json"))
    if "partition" in info:
        from .partition import configure
        configure(plan, info["partition"])
    if keep_layers and quantize_layers:
        raise ValueError("--keep-layer 和 --quantize-layer 请选择其中一种。")
    for key, selection in (("hybrid_layers", keep_layers), ("quantize_layers", quantize_layers)):
        if not selection:
            continue
        if plan["quant_mode"] != "hybrid":
            raise ValueError("按层选择需与 --quant-mode hybrid 一起使用。")
        if any(not name.strip() for name in selection) or len(set(selection)) != len(selection):
            raise ValueError("请填写不重复且非空的 SDK 层名。")
        plan[key] = list(selection)
    return plan, samples
