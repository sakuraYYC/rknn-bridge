"""Numerically compare a built Toolkit2 simulator graph with CPU ONNX Runtime."""

import math
from pathlib import Path

import numpy as np


def top_two(values):
    """Keep the SDK's unmodified scores. Ties use the first class index."""
    scores = np.asarray(values).astype(np.float64, copy=True).reshape(-1)
    if scores.size < 2 or not np.isfinite(scores).all():
        raise ValueError("Two finite class scores required")
    first = int(scores.argmax())
    best = float(scores[first])
    scores[first] = -np.inf
    second = int(scores.argmax())
    return [first, best, second, float(scores[second])]


def _scale_chunk(values, previous_scale):
    """Normalize before squaring, and return the factor for older accumulators."""
    scale = max(previous_scale, float(np.max(np.abs(values))))
    if scale == 0.0:
        return values, 1.0, scale
    return values / scale, previous_scale / scale, scale


class OutputErrors:
    def __init__(self, name):
        self.name = name
        self.elements = 0
        self.abs_sum = self.squared_error = self.max_abs = 0.0
        self.ref_squared = self.actual_squared = self.dot = 0.0
        self.ref_scale = self.actual_scale = 0.0
        self.worst_sample = None
        self.worst_sample_mae = -1.0
        self.peak_sample = None
        self.peak_squared = 0.0

    def add(self, reference, actual, sample):
        reference = np.asarray(reference)
        actual = np.asarray(actual)
        if reference.shape != actual.shape or reference.size == 0:
            raise ValueError("Output {} sample {} has incompatible shapes {} vs {}".format(
                self.name, sample, reference.shape, actual.shape))
        if reference.dtype.kind not in "biuf" or actual.dtype.kind not in "biuf":
            raise ValueError("Output {} must be a real numeric tensor".format(self.name))
        if reference.dtype.kind == "f" and actual.dtype.kind != "f":
            raise ValueError("Simulator returned integer codes for float output {}".format(self.name))
        sample_abs = sample_squared = 0.0
        for start in range(0, reference.size, 65536):
            end = start + 65536
            pair = (reference.flat[start:end], actual.flat[start:end])
            for arr in pair:
                if arr.dtype.kind in "iu" and (int(arr.max()) > 2 ** 53 or int(arr.min()) < -(2 ** 53)):
                    raise ValueError("Output {} exceeds exact float64 integer range".format(self.name))
            a, b = (arr.astype(np.float64, copy=False) for arr in pair)
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Non-finite output {} at sample {}".format(self.name, sample))
            with np.errstate(over="ignore"):
                delta = a - b
            if not np.isfinite(delta).all():
                raise ValueError("Output {} exceeded float64 absolute error range".format(self.name))
            delta, error_ratio, self.max_abs = _scale_chunk(delta, self.max_abs)
            a, ref_ratio, self.ref_scale = _scale_chunk(a, self.ref_scale)
            b, actual_ratio, self.actual_scale = _scale_chunk(b, self.actual_scale)
            # Each sum stays in units of its own running maximum. The separate
            # reference and actual scales cancel in cosine even for very
            # different magnitudes. No squared physical scale is formed.
            abs_chunk = float(np.abs(delta).sum())
            self.abs_sum = self.abs_sum * error_ratio + abs_chunk
            sample_abs = sample_abs * error_ratio + abs_chunk
            # Keep all three in the same units as the scale grows, even
            # halfway through a row. No tensor or list of rows is retained.
            squared_chunk = float(np.dot(delta, delta))
            ratio = error_ratio ** 2
            self.squared_error = self.squared_error * ratio + squared_chunk
            self.peak_squared *= ratio
            sample_squared = sample_squared * ratio + squared_chunk
            self.dot = self.dot * ref_ratio * actual_ratio + float(np.dot(a, b))
            self.ref_squared = self.ref_squared * ref_ratio ** 2 + float(np.dot(a, a))
            self.actual_squared = self.actual_squared * actual_ratio ** 2 + float(np.dot(b, b))
        self.elements += reference.size
        sample_mae = self.max_abs * (sample_abs / reference.size)
        if sample_mae > self.worst_sample_mae:
            self.worst_sample, self.worst_sample_mae = sample, sample_mae
        if self.peak_sample is None or sample_squared > self.peak_squared:
            self.peak_sample, self.peak_squared = sample, sample_squared

    def report(self):
        if not all(math.isfinite(x) for x in (self.ref_squared, self.actual_squared,
                   self.squared_error, self.dot, self.abs_sum)):
            raise ValueError("Output {} exceeded float64 metric range".format(self.name))
        if self.ref_squared and self.actual_squared:
            cosine = self.dot / math.sqrt(self.ref_squared) / math.sqrt(self.actual_squared)
            cosine = min(1.0, max(-1.0, cosine))
        else:
            cosine = float(self.ref_squared == self.actual_squared)
        share = self.peak_squared / self.squared_error if self.squared_error else 0.0
        return {"name": self.name, "elements": self.elements, "mae": self.max_abs * (self.abs_sum / self.elements),
                "rmse": self.max_abs * math.sqrt(self.squared_error / self.elements), "max_abs": self.max_abs,
                "squared_error_peak": {"sample": self.peak_sample, "share": share},
                "cosine": cosine, "worst_sample": self.worst_sample,
                "worst_sample_mae": self.worst_sample_mae}


def simulator_order(sim, attrs, expected, output):
    source = "outputs" if output else "inputs"
    # These internals are specific to pinned Toolkit2 2.5.0. Both the simulator
    # execution graph and its indexed I/O metadata must identify the same ports.
    names = list(getattr(sim.ir, source))
    indexed = {k: value["idx"] for k, value in attrs.items() if value["is_output"] == output}
    if (len(names) != len(expected) or set(names) != set(expected)
            or indexed != {name: i for i, name in enumerate(names)}):
        raise ValueError("Cannot identify simulator {} by exact ONNX name and SDK index: {}".format(source, names))
    return names


def reference_input(raw, info, attr, mean, std):
    """The simulator consumes raw data; ONNX receives externally normalized data."""
    if list(raw.shape) != info["shape"] or raw.dtype != np.dtype(info["dtype"]):
        raise ValueError("{} expects {} {}, received {} {}".format(
            info["name"], info["dtype"], info["shape"], raw.dtype, list(raw.shape)))
    if raw.dtype.kind not in "biuf" or not np.isfinite(raw).all():
        raise ValueError("{} requires finite real numeric input".format(info["name"]))
    if list(attr["shape"]) != list(raw.shape) or attr.get("rgb2bgr", False):
        raise ValueError("Unsupported simulator input transformation for {}".format(info["name"]))
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    # Match the preprocessing actually compiled by this SDK, including defaults.
    if (not np.all(np.asarray(attr["mean"], dtype=np.float32) == mean.astype(np.float32))
            or not np.all(np.asarray(attr["std"], dtype=np.float32) == std.astype(np.float32))):
        raise ValueError("SDK preprocessing differs from the plan for {}".format(info["name"]))
    if np.all(mean == 0) and np.all(std == 1):
        return raw
    if raw.dtype.kind != "f":
        raise ValueError("Nonidentity preprocessing requires a floating-point ONNX input")
    if np.all(mean == mean[0]) and np.all(std == std[0]):
        mean, std = mean[0], std[0]
    else:
        source_layout = info.get("layout", "unknown").lower()
        if raw.ndim != 4 or source_layout not in ("nchw", "nhwc") or source_layout != attr["layout_ori"]:
            raise ValueError("Channel axis differs or is unknown for {}".format(info["name"]))
        axis = 1 if source_layout == "nchw" else 3
        shape = [1] * raw.ndim
        shape[axis] = -1
        mean, std = mean.reshape(shape), std.reshape(shape)
    normalized = ((raw.astype(np.float64) - mean) / std).astype(raw.dtype)
    if not np.isfinite(normalized).all():
        raise ValueError("Non-finite normalized validation input {}".format(info["name"]))
    return normalized


def compiler_ports(sim, inputs, outputs):
    """Freeze the compiler view before a device is involved (Toolkit2 2.5)."""
    result = {"inputs": [], "outputs": []}
    for key, names in (("inputs", inputs), ("outputs", outputs)):
        for index, name in enumerate(names):
            attr = sim.inputs_meta["attrs"][name]
            shape = list(attr["shape"])
            layout = "UNDEFINED"
            if len(shape) == 4:
                layout = "NHWC" if key == "inputs" else "NCHW"
                if key == "inputs" and attr["layout_ori"] == "nchw":
                    shape = [shape[0], shape[2], shape[3], shape[1]]
            table = sim.quant_tab
            matching = [table[n] for n in (name + "_int8", name + "_uint8", name) if n in table
                        and table[n]["dtype"] in ("int8", "uint8")]
            port = {"index": index, "name": name, "layout": layout, "shape": shape}
            if matching:
                q = matching[0]
                if len(q["scale"]) != 1 or len(q["zero_point"]) != 1:
                    raise ValueError("Only per-tensor port quantization is supported")
                port.update(dtype=q["dtype"].upper(), quantization="AFFINE",
                            scale=float(q["scale"][0]), zero_point=int(q["zero_point"][0]))
            else:
                port.update(dtype="FP16", quantization="AFFINE", scale=1.0, zero_point=0)
            result[key].append(port)
    return result


def evaluate(sdk, job):
    import onnxruntime as ort

    if job["family"] != "toolkit2":
        raise ValueError("Toolkit 1.7.5 requires hardware for inference")
    if sdk.init_runtime() != 0:
        raise RuntimeError("Unable to initialize the Toolkit2 host simulator")
    sim = sdk.rknn_base.simulator
    attrs = sim.inputs_meta["attrs"]
    session = ort.InferenceSession(job["model"], providers=["CPUExecutionProvider"])
    original = (ort.InferenceSession(job["original_model"], providers=["CPUExecutionProvider"])
                if job.get("original_model") else None)
    graph_inputs = [port.name for port in session.get_inputs()]
    graph_outputs = [port.name for port in session.get_outputs()]
    part = job.get("partition")
    ports = part["prefix_outputs"] if part else job["outputs"]
    if graph_inputs != [v["name"] for v in job["inputs"]] or graph_outputs != [v["name"] for v in ports]:
        raise ValueError("ONNX Runtime I/O names differ from the plan")
    in_order = simulator_order(sim, attrs, graph_inputs, False)
    out_order = simulator_order(sim, attrs, graph_outputs, True)
    tail = None
    if part:
        session = ort.InferenceSession("/input/full.onnx", providers=["CPUExecutionProvider"])
        tail = ort.InferenceSession("/input/tail.onnx", providers=["CPUExecutionProvider"])
        graph_outputs = [port.name for port in session.get_outputs()]
        if (graph_outputs != [v["name"] for v in job["outputs"]] or len(out_order) != 1
                or tail.get_inputs()[0].name != part["cut"]["tensor"] or original is not None):
            raise ValueError("CPU tail, NPU boundary or reference output mismatch")
    # Toolkit2 represents original ONNX axes using layout_ori even if a leading
    # Transpose makes the source semantics NHWC. Follow the actual import metadata.
    formats = [attrs[n]["layout_ori"] if len(attrs[n]["shape"]) == 4 else "nchw" for n in in_order]
    if any(fmt not in ("nchw", "nhwc") for fmt in formats):
        raise ValueError("Unrecognized SDK input axis convention")
    def run(manifest):
        return _run_manifest(sdk, job, manifest, session, graph_inputs, graph_outputs,
                             attrs, in_order, out_order, formats, original, tail)

    report = run(job["validation_dataset"])
    if job.get("compiler_ports"):
        report["compiler_ports"] = compiler_ports(sim, in_order, out_order)
        report["source_layouts"] = {name: attrs[name]["layout_ori"].upper() for name in in_order
                                    if len(attrs[name]["shape"]) == 4}
    if "holdout_dataset" in job:
        report["holdout"] = run(job["holdout_dataset"])
    return report


def _run_manifest(sdk, job, manifest, session, graph_inputs, graph_outputs, attrs, in_order, out_order, formats,
                  original=None, tail=None):
    errors = {name: OutputErrors(name) for name in graph_outputs}
    drift = {name: OutputErrors(name) for name in graph_outputs} if original else {}
    final = {name: OutputErrors(name) for name in graph_outputs} if original else {}
    predictions = {"reference": [], "observed": []}
    ranks = []
    means = job.get("mean_values") or [[0]] * len(graph_inputs)
    stds = job.get("std_values") or [[1]] * len(graph_inputs)
    samples = 0
    with open(manifest, encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            samples += 1
            if len(fields) != len(graph_inputs):
                raise ValueError("Wrong number of validation inputs on sample {}".format(samples))
            raw, reference = {}, {}
            for path, info, mean, std in zip(fields, job["inputs"], means, stds, strict=True):
                if Path(path).suffix.lower() != ".npy":
                    raise ValueError("Validation inputs must be .npy files")
                name = info["name"]
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if not isinstance(array, np.ndarray):
                    raise ValueError("Expected a single NumPy tensor at {}".format(path))
                reference[name] = reference_input(array, info, attrs[name], mean, std)
                raw[name] = array
            golden = session.run(graph_outputs, reference)
            source = dict(zip(graph_outputs, original.run(graph_outputs, reference), strict=True)) if original else {}
            observed = sdk.inference(inputs=[raw[n] for n in in_order], data_format=formats)
            if not isinstance(observed, (tuple, list)) or len(observed) != len(out_order):
                raise RuntimeError("Incomplete simulator output at validation sample {}".format(samples))
            outputs = dict(zip(out_order, observed, strict=True))
            if tail is not None:
                boundary = np.asarray(observed[0], dtype=np.float32)
                if list(boundary.shape) != job["partition"]["cut"]["shape"] or not np.isfinite(boundary).all():
                    raise ValueError("NPU boundary must match the frozen cut")
                outputs = dict(zip(graph_outputs, tail.run(graph_outputs, {out_order[0]: boundary}), strict=True))
            for position, (name, target) in enumerate(zip(graph_outputs, golden, strict=True)):
                errors[name].add(target, outputs[name], samples)
                if original:
                    drift[name].add(source[name], target, samples)
                    final[name].add(source[name], outputs[name], samples)
                if job.get("capture"):
                    dest = Path(job["output"]).parent / f"result-{samples}-{position}.npy"
                    np.save(dest, outputs[name], allow_pickle=False)
                if name == job.get("class_output"):
                    shape = target.shape
                    if (len([d for d in shape if d != 1]) != 1 or target.size < 2
                            or (len(shape) > 1 and shape[0] != 1)
                            or predictions.setdefault("classes", target.size) != target.size):
                        raise ValueError("Classification requires one fixed-size score vector per sample")
                    predictions["reference"].append(int(np.argmax(source.get(name, target))))
                    predictions["observed"].append(int(np.argmax(outputs[name])))
                    if job.get("export_top2"):
                        ranks.append(top_two(outputs[name]))
    if samples == 0:
        raise ValueError("Validation manifest contains no samples")
    report = {"samples": samples, "outputs": [errors[n].report() for n in graph_outputs]}
    if original:
        report["drift"] = {"float": [drift[n].report() for n in graph_outputs],
                           "quantization": [errors[n].report() for n in graph_outputs],
                           "end_to_end": [final[n].report() for n in graph_outputs]}
    if job.get("class_output"):
        report["predictions"] = predictions
        if job.get("export_top2"):
            report["top2"] = ranks
    return report
