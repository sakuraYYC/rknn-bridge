"""Run only the ONNX validation split in the supervised, SDK-free worker."""

import hashlib
import math

import numpy as np

from ..json_input import canonical_digest, read_json
from ..sdk_evaluate import reference_input
from .files import MIB, SHA, local

MAX_OUTPUTS = 64
MAX_BYTES = 256 * MIB


class Distribution:
    """Element-weighted RMS without squaring a large number in its original scale."""

    def __init__(self, name):
        self.name = name
        self.scale = 0.0
        self.squares = 0.0
        self.count = self.zeros = 0
        self.low, self.high = math.inf, -math.inf
        self.shape = self.dtype = None
        self.variable = False
        self.digests = set()
        self.trace = hashlib.sha256()

    def add(self, arr, n):
        if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "biuf" or not arr.size:
            raise ValueError(f"验证样本 #{n} 的 {self.name} 需要非空实数张量。")
        if self.shape is None:
            self.shape, self.dtype = list(arr.shape), arr.dtype.name
        self.variable |= self.shape != list(arr.shape)
        digest = hashlib.sha256(canonical_digest([list(arr.shape), arr.dtype.name]).encode())
        flat = arr.reshape(-1)
        for start in range(0, arr.size, 131072):
            block = flat[start : start + 131072]
            digest.update(block.tobytes())
            x = block.astype(np.float64)
            if not np.isfinite(x).all():
                raise ValueError(
                    f"验证样本 #{n} 的输出 {self.name} 存在 NaN 或 Inf，请核对预处理和模型。"
                )
            self.low = min(self.low, float(x.min()))
            self.high = max(self.high, float(x.max()))
            self.zeros += int(x.size - np.count_nonzero(x))
            self.count += x.size
            scale = max(abs(self.low), abs(self.high))
            if scale:
                self.squares = self.squares * (self.scale / scale) ** 2 + float(
                    np.square(x / scale).sum()
                )
                self.scale = scale
        self.digests.add(digest.digest())
        self.trace.update(digest.digest())

    def finish(self):
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": self.shape,
            "variable_shape": self.variable,
            "min": self.low,
            "max": self.high,
            "rms": self.scale * math.sqrt(min(1, self.squares / self.count)),
            "elements": self.count,
            "zeros": self.zeros,
            "distinct": len(self.digests),
            "sha256": self.trace.hexdigest(),
        }


def _session(model, plan):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError(
            '请先安装 ONNX Runtime，例如 python -m pip install "onnxruntime>=1.18,<2"。'
        ) from exc
    ports = plan["outputs"]
    if not 1 <= len(ports) <= MAX_OUTPUTS:
        raise ValueError("浮点试跑只支持 1 至 64 个输出。")
    size = 0
    for output in ports:
        dims = output.get("shape")
        if dims and all(type(d) is int and d > 0 for d in dims):
            try:
                size += math.prod(dims) * np.dtype(output["dtype"]).itemsize
            except TypeError as exc:
                raise ValueError("暂不支持此输出类型的浮点试跑。") from exc
    if size > MAX_BYTES:
        raise ValueError("浮点试跑每个样本的输出总量上限为 256 MiB。")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(
            f"ONNX Runtime 无法初始化模型。请检查算子、IR 和 opset 版本。{str(exc)[:320]}"
        ) from exc
    return session, ort.__version__


def run(model, result, cfg, folder, progress):
    plan = result["plan"]
    port = plan["inputs"][0]
    mean = (plan.get("mean_values") or [[0]])[0]
    std = (plan.get("std_values") or [[1]])[0]
    attr = dict(port, mean=mean, std=std, layout_ori=port.get("layout", "unknown").lower())
    progress("baseline", "在本机 CPU 上加载原始 ONNX")
    session, version = _session(model, plan)
    split = result["dataset"]["splits"]["validation"]
    rows = [s for s in read_json(local(folder, "samples.json"))["rows"] if s["part"] == "validation"]
    if (
        not rows
        or len(rows) != split["count"]
        or canonical_digest([s["tensor"] for s in rows]) != split["sha256"]
        or [r["file"] for r in rows]
        != local(folder, "validation.txt").read_text(encoding="utf8").splitlines()
    ):
        raise ValueError("验证集编号与输入张量不一致。")
    outputs = {p["name"]: Distribution(p["name"]) for p in plan["outputs"]}
    if [s.name for s in session.get_inputs()] != [port["name"]] or [
        o.name for o in session.get_outputs()
    ] != list(outputs):
        raise ValueError("ONNX Runtime 端口与模型检查结果不一致。")
    target = cfg["labels"]["output"] if cfg["labels"] else None
    predictions = []
    for n, row in enumerate(rows, 1):
        if n == 1 or n % 16 == 0 or n == len(rows):
            progress("baseline", f"本机 CPU 浮点试跑，验证样本 {n}/{len(rows)}")
        raw = np.load(local(folder, row["file"]), allow_pickle=False)
        tensor = reference_input(raw, port, attr, mean, std)
        try:
            values = session.run(list(outputs), {port["name"]: tensor})
        except Exception as exc:
            raise ValueError(f"验证样本 #{n} 试跑失败，请核对输入尺寸和算子。{str(exc)[:320]}") from exc
        if sum(getattr(v, "nbytes", 0) for v in values) > MAX_BYTES:
            raise ValueError(f"验证样本 #{n} 输出超过 256 MiB。")
        for (name, stats), value in zip(outputs.items(), values, strict=True):
            stats.add(value, n)
            if name == target:
                if (
                    sum(d != 1 for d in value.shape) != 1
                    or value.ndim > 1
                    and value.shape[0] != 1
                    or stats.variable
                    or not 0 <= row["label"] < value.size
                ):
                    raise ValueError(f"验证样本 #{n} 无法按单样本分类向量核对标签。")
                predictions.append({"sample": n, "label": row["label"], "top1": int(value.argmax())})
    cls = None
    if predictions:
        cls = {
            "output": target,
            "correct": sum(p["top1"] == p["label"] for p in predictions),
            "predictions": predictions,
        }
    return {
        "kind": "onnx_baseline",
        "schema_version": 1,
        "provider": "CPUExecutionProvider",
        "runtime": version,
        "model_sha256": result["model_sha256"],
        "config_sha256": result["config_sha256"],
        "samples": len(rows),
        "validation_sha256": split["sha256"],
        "outputs": [s.finish() for s in outputs.values()],
        "classification": cls,
    }


def verify(doc, model_sha, plan, config, split):
    n = split["count"]
    if (
        doc["kind"] != "onnx_baseline"
        or doc["schema_version"] != 1
        or doc["provider"] != "CPUExecutionProvider"
        or doc["model_sha256"] != model_sha
        or doc["config_sha256"] != canonical_digest(config)
        or doc["samples"] != n
        or n != config["validation"]
        or n < 1
        or doc["validation_sha256"] != split["sha256"]
        or [o["name"] for o in doc["outputs"]] != [o["name"] for o in plan["outputs"]]
    ):
        raise ValueError("浮点试跑与模型、输入配置或验证集不匹配。")
    for out in doc["outputs"]:
        if (
            not SHA.fullmatch(out["sha256"])
            or not 0 <= out["zeros"] <= out["elements"]
            or out["elements"] < n
            or not 1 <= out["distinct"] <= n
            or out["min"] > out["max"]
            or not 0 <= out["rms"] <= max(abs(out["min"]), abs(out["max"]))
            or not all(math.isfinite(out[k]) for k in ("min", "max", "rms"))
        ):
            raise ValueError("浮点输出统计无效。")
    cls = doc["classification"]
    labels = config["labels"]
    if (not labels and cls is not None) or (
        labels
        and (
            not cls
            or cls["output"] != labels["output"]
            or [p["sample"] for p in cls["predictions"]] != list(range(1, n + 1))
            or cls["correct"] != sum(p["top1"] == p["label"] for p in cls["predictions"])
        )
    ):
        raise ValueError("浮点分类结果与验证样本不一致。")
