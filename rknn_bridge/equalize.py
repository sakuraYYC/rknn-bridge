"""Conservative, data-free power-of-two cross-layer equalization for ONNX.

The validation data is used exclusively as an equivalence gate, never to fit
a scaling factor. Only local, private affine -> Relu -> affine chains qualify.
"""

import hashlib
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from .dataset import _publish
from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .inspect_model import _uses_external_data, inspect_model
from .plan import read_dataset
from .recipe import write_json_new
from .validation import prepare_validation


class _Skip(Exception):
    """A well-formed chain that cannot be handled without changing the graph."""


def _axes(node):
    """Output, input channel axes of the stored weight, not the transposed view."""
    attrs = {a.name: a.i for a in node.attribute}
    if node.op_type == "Conv":
        if attrs.get("group", 1) != 1:
            raise _Skip("group_convolution")
        return 0, 1
    if attrs.get("transA", 0):
        raise _Skip("transposed_input")
    return (0, 1) if attrs.get("transB", 0) else (1, 0)


def _peak(array, axis):
    other = tuple(i for i in range(array.ndim) if i != axis)
    return np.max(np.abs(array), axis=other).astype(np.float64)


def _shift(array, axis, offsets):
    view = [1] * array.ndim
    view[axis] = len(offsets)
    exps = offsets.reshape(view)
    # An extreme exponent could overflow a bias or silently flush a tiny
    # weight to zero. Refuse even a one-bit irreversible change.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = np.ldexp(array, exps)
        if not np.isfinite(result).all() or not np.array_equal(np.ldexp(result, -exps), array):
            raise _Skip("non_reversible_shift")
    return result


def _adjust(left, right, private):
    linear = ("Gemm", "MatMul", "Conv")
    if (left is None or left.op_type not in linear or right.op_type not in linear
            or (left.op_type == "Conv") != (right.op_type == "Conv")):
        raise _Skip("unsupported_neighbors")
    out_axis, _ = _axes(left)
    _, in_axis = _axes(right)
    a, b = private(left.input[1]), private(right.input[1])
    if (left.op_type == "Conv" and (a.ndim < 3 or a.ndim != b.ndim)
            or left.op_type != "Conv" and (a.ndim != 2 or b.ndim != 2)):
        raise _Skip("unsupported_weight_rank")
    if a.shape[out_axis] != b.shape[in_axis]:
        raise _Skip("incompatible_channels")
    first, second = _peak(a, out_axis), _peak(b, in_axis)
    live = (first > 0) & (second > 0)
    offsets = np.zeros(first.size, dtype=np.int32)
    ratio = np.log2(second[live]) - np.log2(first[live])
    offsets[live] = np.clip(np.rint(0.5 * ratio), -12, 12).astype(np.int32)
    if not offsets.any():
        raise _Skip("already_balanced_or_zero")
    updates = {left.input[1]: _shift(a, out_axis, offsets),
               right.input[1]: _shift(b, in_axis, -offsets)}
    if len(left.input) > 2 and left.input[2]:
        bias = private(left.input[2])
        if bias.shape not in ((len(offsets),), (1, len(offsets))):
            raise _Skip("unsupported_bias_broadcast")
        updates[left.input[2]] = _shift(bias, bias.ndim - 1, offsets)
    report = {
        "left": left.output[0], "right": right.output[0], "channels": len(offsets),
        "changed": int(np.count_nonzero(offsets)), "zero_range": int((~live).sum()),
        "exponents": {str(e): n for e, n in sorted(Counter(offsets.tolist()).items())},
        "max_log2_ratio_before": float(np.max(np.abs(ratio))),
        "max_log2_ratio_after": float(np.max(np.abs(ratio - 2 * offsets[live]))),
    }
    return updates, report


def balance_graph(model):
    """Return a copy. No changes to connectivity, attributes or graph boundaries."""
    if (_uses_external_data(model) or model.functions or model.training_info or model.graph.sparse_initializer
            or any(n.domain not in ("", "ai.onnx") or any(
                a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute
            ) for n in model.graph.node)):
        raise ValueError("均衡只支持内置权重、无子图和自定义算子的普通 ONNX 推理图。")
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise ValueError(f"ONNX 校验失败，无法均衡。{exc}") from exc
    result = onnx.ModelProto()
    result.CopyFrom(model)
    graph = result.graph
    boundary = {v.name for v in (*graph.input, *graph.output)}
    initializers = {v.name: v for v in graph.initializer}
    producers = {name: n for n in graph.node for name in n.output if name}
    users = defaultdict(list)
    for node in graph.node:
        for name in node.input:
            if name:
                users[name].append(node)

    def private(name):
        if name not in initializers or name in boundary or len(users[name]) != 1:
            raise _Skip("shared_or_dynamic_parameter")
        arr = numpy_helper.to_array(initializers[name])
        if arr.dtype != np.float32 or not arr.size or not np.isfinite(arr).all():
            raise _Skip("requires_finite_fp32")
        return arr

    pairs, skipped = [], []
    for relu in graph.node:
        if relu.op_type != "Relu":
            continue
        x, y = relu.input[0], relu.output[0]
        try:
            if x in boundary or y in boundary or len(users[x]) != 1 or len(users[y]) != 1:
                raise _Skip("branched_or_public_activation")
            right = users[y][0]
            if not right.input or right.input[0] != y:
                raise _Skip("activation_not_first_input")
            updates, report = _adjust(producers.get(x), right, private)
        except _Skip as exc:
            skipped.append({"activation": y, "reason": str(exc)})
            continue
        # All tests, including the bias guard, succeeded before touching any
        # tensor. In a longer chain the next pair sees the updated weights.
        for name, value in updates.items():
            tensor = initializers[name]
            tensor.ClearField("float_data")
            tensor.raw_data = value.astype("<f4", copy=False).tobytes()
        pairs.append({"activation": y, **report})
    return result, {"pairs": pairs, "skipped": skipped}


MAX_FLOAT_DRIFT = 1e-5


def verify_outputs(original, candidate, inputs, tensors, *, plan=None):
    """Gate both graph transforms before the compiler sees any samples."""
    from .sdk_evaluate import OutputErrors, reference_input
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError('均衡需要 ONNX Runtime CPU，请安装 "rknn-bridge[equalize]"。') from exc
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        sessions = [ort.InferenceSession(m.SerializeToString(), sess_options=options,
                                        providers=["CPUExecutionProvider"]) for m in (original, candidate)]
        names = [o.name for o in sessions[0].get_outputs()]
        if not names or names != [o.name for o in sessions[1].get_outputs()] or not tensors:
            raise ValueError("均衡前后的输出清单不一致，或缺少验证数据。")
        errors = {name: OutputErrors(name) for name in names}
        means = (plan or {}).get("mean_values") or [[0]] * len(inputs)
        stds = (plan or {}).get("std_values") or [[1]] * len(inputs)
        for index, row in enumerate(tensors, 1):
            feeds = {spec["name"]: np.load(p, allow_pickle=False) for spec, p in zip(inputs, row, strict=True)}
            for spec, mean, std in zip(inputs, means, stds, strict=True):
                name = spec["name"]
                attr = dict(shape=spec["shape"], layout_ori=spec.get("layout", "unknown").lower(),
                            mean=mean, std=std)
                feeds[name] = reference_input(feeds[name], spec, attr, mean, std)
            before, after = (session.run(names, feeds) for session in sessions)
            for name, a, b in zip(names, before, after, strict=True):
                if (not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray)
                        or not a.size or a.dtype.kind not in "biuf" or a.dtype != b.dtype
                        or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all()):
                    raise ValueError(f"第 {index} 组的输出 {name} 类型、形状不匹配或含非有限数值，已取消导出。")
                errors[name].add(a, b, index)
                if errors[name].max_abs > MAX_FLOAT_DRIFT:
                    raise ValueError(f"第 {index} 组输出 {name} 浮点漂移 {errors[name].max_abs:.8g} "
                                     f"超过 {MAX_FLOAT_DRIFT}，已取消导出。")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"ONNX Runtime CPU 无法完成均衡复核，已取消导出。{exc}") from exc
    return {"backend": "ONNX Runtime CPU", "version": ort.__version__, "outputs": names, "rows": len(tensors),
            "max_abs_error": max(e.max_abs for e in errors.values()), "limit": MAX_FLOAT_DRIFT,
            "metrics": [e.report() for e in errors.values()],
            "tensors_sha256": dataset_signature(DatasetFingerprints().rows(tensors))}


def equalize(source, validation, output, *, resize=False):
    output = Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"输出目录已存在，请指定新目录：{output}")
    source = Path(source)
    digest = file_digest(source)
    info = inspect_model(source)
    inputs = info["inputs"]
    if not inputs or any(not t["shape"] or any(type(d) is not int or d < 1 for d in t["shape"]) for t in inputs):
        raise ValueError("均衡复核需要静态的 ONNX 输入形状。")
    model = onnx.load_model(str(source), format="protobuf", load_external_data=False)
    candidate, changes = balance_graph(model)
    if not changes["pairs"]:
        reasons = ", ".join(sorted({row["reason"] for row in changes["skipped"]})) or "no_relu"
        raise ValueError(f"未找到可安全调整的 ReLU 相邻层。{reasons}")
    rows = read_dataset(Path(validation), len(inputs))
    with tempfile.TemporaryDirectory() as scratch:
        tensors = prepare_validation(info, rows, scratch, resize=resize)
        proof = verify_outputs(model, candidate, inputs, tensors)
    if digest != file_digest(source):
        raise ValueError("均衡过程中原始模型发生变化，已取消导出。")
    payload = candidate.SerializeToString()
    report = {"schema_version": 1, "method": "power2_cross_layer_equalization",
              "source_sha256": digest, "equalized_sha256": hashlib.sha256(payload).hexdigest(),
              "resize": resize, "verification": proof, **changes}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rknn-cle-") as folder:
        staging = Path(folder)
        (staging / "equalized.onnx").write_bytes(payload)
        write_json_new(staging / "equalization.json", report)
        _publish(staging, output)
    return report
