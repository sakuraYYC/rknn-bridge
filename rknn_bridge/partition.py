"""Cut a single static float bridge, keeping the complete graph as the oracle."""

from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx

from .deployment import directory
from .equalize import MAX_FLOAT_DRIFT
from .fingerprints import file_digest
from .inspect_model import inspect_model
from .json_input import read_json
from .plan import read_dataset
from .recipe import read_recipe, save_recipe, write_json_new
from .sdk_evaluate import OutputErrors, reference_input
from .study import decide
from .validation import prepare_validation

MARKER = "rknn_bridge.cpu_tail"


def cut_model(model, prefix):
    """Pick the last matching node. Reject cuts that require unrecorded skip tensors."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("切图需要非空的节点名或张量名前缀。")
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    nodes = list(graph.graph.node)
    matches = [(i, n) for i, n in enumerate(nodes) if n.name.startswith(prefix)
               or any(o.startswith(prefix) for o in n.output)]
    if not matches:
        raise ValueError("切点前缀未匹配任何节点。")
    i, node = matches[-1]
    if len(node.output) != 1 or i == len(nodes) - 1:
        raise ValueError("切点需要单一中间输出并保留非空 CPU 子图。")
    name = node.output[0]
    sources = [v.name for v in graph.graph.input]
    outputs = [v.name for v in graph.graph.output]
    if name in outputs:
        raise ValueError("切点不能同时为最终输出。")
    frontier = {o for n in nodes[:i + 1] for o in n.output} | set(sources)
    used = {v for n in nodes[i + 1:] for v in n.input if v}
    if (used | set(outputs)) & frontier != {name}:
        raise ValueError("该切点存在残差或旁路，需要传递多个张量。请选择单一边界。")
    info = next((v for v in graph.graph.value_info if v.name == name), None)
    if info is None or info.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError("中间张量须为已知形状的 float32。")
    dims = [d.dim_value for d in info.type.tensor_type.shape.dim]
    if not dims or min(dims) <= 0:
        raise ValueError("切图暂不支持动态边界。")
    try:
        extractor = onnx.utils.Extractor(graph)
        front = extractor.extract_model(sources, [name])
        tail = extractor.extract_model([name], outputs)
        for section in (front, tail):
            onnx.checker.check_model(section)
    except Exception as exc:
        raise ValueError("切图后存在未满足的输入依赖。") from exc
    return front, tail, {"prefix": prefix, "node": node.name or name, "tensor": name, "shape": dims,
                         "dtype": "float32", "cpu_nodes": [n.name or n.output[0] for n in tail.graph.node]}


def verify_boundary(plan, full, front, tail, tensors):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError('切图需要 "rknn-bridge[experiment]"。') from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    original, a, b = [ort.InferenceSession(m.SerializeToString(), sess_options=options,
                                          providers=["CPUExecutionProvider"]) for m in (full, front, tail)]
    metrics = [OutputErrors(v.name) for v in original.get_outputs()]
    for i, row in enumerate(tensors, 1):
        feeds = {}
        for j, (source, port) in enumerate(zip(row, plan["inputs"], strict=True)):
            mean = plan["mean_values"][j] if plan.get("mean_values") else [0]
            std = plan["std_values"][j] if plan.get("std_values") else [1]
            attr = dict(shape=port["shape"], layout_ori=port["layout"].lower(), mean=mean, std=std)
            feeds[port["name"]] = reference_input(np.load(source, allow_pickle=False), port, attr, mean, std)
        expected = original.run(None, feeds)
        data = a.run(None, feeds)[0]
        actual = b.run(None, {b.get_inputs()[0].name: data})
        for error, x, y in zip(metrics, expected, actual, strict=True):
            error.add(x, y, i)
            if error.max_abs > MAX_FLOAT_DRIFT:
                raise ValueError("切图后的浮点误差超限。")
    return {"backend": "ONNX Runtime CPU", "rows": len(tensors), "limit": MAX_FLOAT_DRIFT,
            "max_abs_error": max(v.max_abs for v in metrics), "metrics": [v.report() for v in metrics]}


def prepare(recipe, prefix, validation, output, *, resize=False, reason=None):
    plan, _, dataset = read_recipe(recipe, include_dataset=True)
    if plan["family"] != "toolkit2" or not dataset or "partition" in plan:
        raise ValueError("切图需要完整的 Toolkit2 校准配方。")
    source = Path(plan["model"])
    digest = file_digest(source)
    model = onnx.load_model(source, load_external_data=False)
    front, tail, cut = cut_model(model, prefix)
    front.metadata_props.add(key=MARKER, value=digest)
    if any(o["dtype"] != "float32" for o in plan["outputs"]):
        raise ValueError("CPU 后半段目前只支持浮点输出。")
    rows = read_dataset(Path(validation), len(plan["inputs"]))
    with tempfile.TemporaryDirectory() as tmp:
        proof = verify_boundary(plan, model, front, tail, prepare_validation(plan, rows, tmp, resize))
    with directory(output) as root:
        shutil.copyfile(source, root / "full.onnx")
        if file_digest(root / "full.onnx") != digest:
            raise ValueError("切图时原始文件发生变化。")
        (root / "front.onnx").write_bytes(front.SerializeToString())
        (root / "tail.onnx").write_bytes(tail.SerializeToString())
        data = {"kind": "split", "schema_version": 1, "cut": cut, "float": proof,
                "reason": reason or "按指定的层前缀保留后续节点在 CPU，验收使用完整 ONNX 的最终输出。",
                "original_sha256": digest, "model_sha256": file_digest(root / "front.onnx"),
                "tail_sha256": file_digest(root / "tail.onnx")}
        write_json_new(root / "partition.json", data)
        save_recipe(root / "front.json", dict(plan, model=str(root / "front.onnx")), dataset)
    return Path(output) / "front.json"


def configure(plan, marker):
    """Applied to all replays, including every candidate and fresh confirmation."""
    source = Path(plan["model"])
    root = source.parent
    data = read_json(root / "partition.json")
    if (data["model_sha256"] != file_digest(source) or data["original_sha256"] != marker
            or marker != file_digest(root / "full.onnx") or data["tail_sha256"] != file_digest(root / "tail.onnx")
            or not 0 <= data["float"]["max_abs_error"] <= MAX_FLOAT_DRIFT):
        raise ValueError("切图文件指纹或浮点对照失败。")
    plan["partition"] = {"cut": data["cut"], "prefix_outputs": plan["outputs"],
                         "original_sha256": marker, "tail_sha256": data["tail_sha256"]}
    plan["outputs"] = inspect_model(root / "full.onnx")["outputs"]


def record(root, plan, study):
    source = Path(plan["model"]).parent
    data = read_json(source / "partition.json")
    part = plan["partition"]
    if (file_digest(source / "tail.onnx") != part["tail_sha256"]
            or file_digest(source / "full.onnx") != part["original_sha256"]):
        raise ValueError("实验期间 CPU 子图或参考模型被替换。")
    shutil.copyfile(source / "tail.onnx", root / "tail.onnx")
    data.update({"end_to_end": study["confirmation"], "passed": decide(study)["status"] == "confirmed",
                 "artifact_sha256": study.get("artifact_sha256")})
    write_json_new(root / "split.json", data)


def verify_split(root, study):
    data = read_json(root / "split.json")
    if (not data["passed"] or data["model_sha256"] != study["model_sha256"]
            or data["artifact_sha256"] != study["artifact_sha256"]
            or data["tail_sha256"] != file_digest(root / "tail.onnx")
            or data["end_to_end"] != study["confirmation"] or decide(study)["status"] != "confirmed"):
        raise ValueError("切图产物或端到端复核不一致。")
    return data


def split(recipe, prefix, validation, output, *, holdout, reason=None, **options):
    from .tuning import tune
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("输出目录已存在。")
    parts = output.with_name(output.name + ".parts")
    front = prepare(recipe, prefix, validation, parts, resize=options.get("resize", False), reason=reason)
    return tune(front, validation, output, holdout=holdout, **options)
