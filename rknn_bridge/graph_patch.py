"""Deterministic, proof-carrying ONNX adaptations for the pinned Toolkit2 profile."""

import copy
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .deployment import directory
from .equalize import MAX_FLOAT_DRIFT, verify_outputs
from .fingerprints import file_digest
from .json_input import read_json
from .plan import make_plan, read_dataset
from .recipe import read_recipe, save_recipe, write_json_new
from .validation import prepare_validation

MARKER = "rknn_bridge.adapted_from"
RULES = {"LayerNormalization", "Softsign"}


def inspect_nodes(model):
    """2.5.0 natively lowers some LayerNorm variants. Do not claim all fail."""
    return [{"name": n.name or n.output[0], "type": n.op_type,
             "reason": "cpu_fallback" if n.op_type == "Softsign" else "check_layernorm"}
            for n in model.graph.node if n.domain in ("", "ai.onnx") and n.op_type in RULES]


def rewrite(model, types):
    graph_model = copy.deepcopy(model)
    graph = graph_model.graph
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if not 11 <= opset <= 21:
        raise ValueError("固定图改写支持 opset 11–21。")
    meta = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    shapes = {v.name: v.type.tensor_type for v in [*meta.input, *meta.value_info, *meta.output]}
    taken = {s for n in graph.node for s in (n.name, *n.input, *n.output)} | {v.name for v in graph.initializer}
    new, changes = [], []
    for index, node in enumerate(graph.node):
        if node.op_type not in types or node.domain not in ("", "ai.onnx"):
            new.append(node)
            continue
        label = node.name or node.output[0]
        x = node.input[0]
        spec = shapes.get(x)
        if (not spec or spec.elem_type != onnx.TensorProto.FLOAT or not spec.HasField("shape")
                or any(node.output[1:])):
            raise ValueError(f"{label} 仅支持已知秩的 FP32 输入和单输出，拒绝不等价改写。")
        prefix = f"bridge_patch_{index}/"
        while any(value.startswith(prefix) for value in taken):
            prefix = "_" + prefix
        before = len(new)

        def constant(name, value, dtype=np.float32):
            key = prefix + name
            graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), key))
            return key

        def add(op, args, tag, *, last=False, **kwargs):
            key = prefix + tag
            result = node.output[0] if last else key + "_out"
            new.append(helper.make_node(op, args, [result], name=key, **kwargs))
            return result

        if node.op_type == "Softsign":
            # The algebraically equivalent Max(x, Sub(0, x)) passed ORT and the
            # simulator, but distorted negative scores in the RK3588 device audit.
            absolute = add("Abs", [x], "abs")
            denom = add("Add", [constant("one", 1), absolute], "denom")
            add("Div", [x, denom], "softsign", last=True)
        elif node.op_type == "LayerNormalization":
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            rank = len(spec.shape.dim)
            axis = attrs.get("axis", -1)
            if (not -rank <= axis < rank or attrs.get("stash_type", 1) != onnx.TensorProto.FLOAT
                    or len(node.input) not in (2, 3)):
                raise ValueError(f"{label} 的轴、输入或累加类型不在固定改写范围内。")
            axes = list(range(axis % rank, rank))
            extra = [constant("axes", axes, np.int64)] if opset >= 18 else []
            reduction = {} if extra else {"axes": axes}
            avg = add("ReduceMean", [x, *extra], "mean", keepdims=1, **reduction)
            centered = add("Sub", [x, avg], "centered")
            square = add("Mul", [centered, centered], "square")
            var = add("ReduceMean", [square, *extra], "variance", keepdims=1, **reduction)
            eps = constant("eps", attrs.get("epsilon", 1e-5))
            adjusted = add("Add", [var, eps], "adjusted")
            root = add("Sqrt", [adjusted], "std")
            normalized = add("Div", [centered, root], "normalized")
            bias = len(node.input) == 3 and node.input[2]
            result = add("Mul", [normalized, node.input[1]], "scale", last=not bias)
            if bias:
                add("Add", [result, bias], "bias", last=True)
        else:
            raise ValueError("无对应的固定改写规则。")
        changes.append({"node": label, "type": node.op_type, "output": node.output[0],
                        "replacements": [{"name": n.name, "type": n.op_type} for n in new[before:]]})
    if not changes:
        raise ValueError("没有匹配的固定改写规则，原模型保持不变。")
    del graph.node[:]
    graph.node.extend(new)
    onnx.checker.check_model(graph_model)
    return graph_model, changes


def adapt(source, validation, output, *, target="rk3588", resize=False, trigger="manual"):
    source = Path(source)
    if source.suffix.lower() == ".json":
        plan, _, dataset = read_recipe(source, include_dataset=True)
        source = Path(plan["model"])
    else:
        plan, _ = make_plan(source, target, [], None)
        dataset = None
    if (plan["family"], plan["version"]) != ("toolkit2", "2.5.0"):
        raise ValueError("适配规则目前只针对 Toolkit2 2.5.0。")
    initial = file_digest(source)
    model = onnx.load_model(source, load_external_data=False)
    if any(v.key == MARKER for v in model.metadata_props):
        raise ValueError("禁止对已经打过补丁的图重复改写。")
    candidate, changes = rewrite(model, RULES)
    candidate.metadata_props.add(key=MARKER, value=initial)
    rows = read_dataset(Path(validation), len(plan["inputs"]))
    with tempfile.TemporaryDirectory() as tmp:
        tensors = prepare_validation(plan, rows, tmp, resize)
        proof = verify_outputs(model, candidate, plan["inputs"], tensors, plan=plan)
    with directory(output) as stage:
        shutil.copyfile(source, stage / "original.onnx")
        if file_digest(stage / "original.onnx") != initial:
            raise ValueError("适配期间原模型内容变化。")
        patched = stage / "adapted.onnx"
        patched.write_bytes(candidate.SerializeToString())
        report = {"kind": "patch", "schema_version": 1, "target": plan["target"],
                  "version": plan["version"], "trigger": trigger, "original_sha256": initial,
                  "model_sha256": file_digest(patched), "nodes": changes, "proof": proof}
        write_json_new(stage / "patch.json", report)
        save_recipe(stage / "adapted.json", dict(plan, model=str(patched.resolve())), dataset)
    return report


def verify_patch_record(record, target, version, model_hash):
    """Validate the numerical certificate as well as the identity of its patched model."""
    from .study import _sha256, _uint
    proof = record["proof"]
    metrics = proof["metrics"]
    if (record.get("kind") != "patch" or record.get("schema_version") != 1
            or record.get("target") != target or record.get("version") != version or version != "2.5.0"
            or record.get("model_sha256") != model_hash or not _sha256(record.get("original_sha256"))
            or not record["nodes"] or any(n["type"] not in RULES or not n["replacements"] for n in record["nodes"])
            or proof["limit"] != MAX_FLOAT_DRIFT or proof["backend"] != "ONNX Runtime CPU"
            or not _uint(proof["rows"], 1) or not _sha256(proof["tensors_sha256"])
            or not metrics or proof["outputs"] != [row["name"] for row in metrics]
            or any(type(v["max_abs"]) not in (int, float) or not 0 <= v["max_abs"] <= MAX_FLOAT_DRIFT
                   for v in metrics)
            or type(proof["max_abs_error"]) not in (int, float)
            or proof["max_abs_error"] != max(row["max_abs"] for row in metrics)):
        raise ValueError("补丁与当前模型、浮点对照或 SDK 不一致，拒绝使用。")


def study_patch(root, study):
    path = Path(root) / "patch.json"
    if (path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024 * 1024
            or not study.get("patch_sha256") or file_digest(path) != study["patch_sha256"]):
        raise ValueError("实验缺少对应补丁或补丁指纹不匹配。")
    record = read_json(path)
    verify_patch_record(record, study["target"], study["sdk_version"], study["model_sha256"])
    return record


def check_patch(plan, *, tensors=None):
    """A model carrying the marker is unusable without its verified siblings."""
    path = Path(plan["model"])
    model = onnx.load_model(path, load_external_data=False)
    mark = next((v.value for v in model.metadata_props if v.key == MARKER), None)
    if mark is None and not (path.name == "adapted.onnx" and (path.parent / "patch.json").exists()):
        return None
    record = read_json(path.parent / "patch.json")
    source = path.parent / "original.onnx"
    try:
        verify_patch_record(record, plan["target"], plan["version"], file_digest(path))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("补丁或浮点证明不完整。") from exc
    if (not mark or mark != record["original_sha256"] or source.is_symlink()
            or mark != file_digest(source)):
        raise ValueError("补丁与原始模型不一致，拒绝编译。")
    original = onnx.load_model(source, load_external_data=False)
    expected, nodes = rewrite(original, RULES)
    expected.metadata_props.add(key=MARKER, value=mark)
    if nodes != record["nodes"] or expected != model:
        raise ValueError("补丁节点不符合当前改写规则，请从原图重新执行 adapt。")
    if tensors is not None:
        verify_outputs(original, model, plan["inputs"], tensors, plan=plan)
    return record
