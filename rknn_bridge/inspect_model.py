"""Read an ONNX graph's declared I/O contract without loading external weights."""

from collections import Counter, defaultdict
from math import prod
from pathlib import Path

import onnx
from google.protobuf.message import DecodeError, Message
from onnx import TensorProto


# These standard operators take [N, C, spatial...] data at input index zero.
_CHANNEL_FIRST = {
    "Conv", "ConvInteger", "ConvTranspose", "QLinearConv",
    "AveragePool", "GlobalAveragePool", "GlobalLpPool", "GlobalMaxPool",
    "LpPool", "MaxPool",
}


def _tensor_info(value):
    if not value.type.HasField("tensor_type"):
        raise ValueError(f"I/O {value.name!r} must have a declared tensor type")
    tensor = value.type.tensor_type
    dtype = TensorProto.DataType.Name(tensor.elem_type).lower()
    if dtype == "undefined":
        raise ValueError(f"I/O {value.name!r} has no declared element type")
    shape = None
    if tensor.HasField("shape"):
        shape = []
        for dimension in tensor.shape.dim:
            field = dimension.WhichOneof("value")
            shape.append(getattr(dimension, field) if field else None)
    return {
        "name": value.name,
        "dtype": {"float": "float32", "double": "float64"}.get(dtype, dtype),
        "shape": shape,
    }


def _input_layout(info, consumers):
    if info["shape"] is None or len(info["shape"]) != 4:
        return "unknown", "Layout inspection requires a declared rank of four"

    evidence = {}
    for node in consumers[info["name"]]:
        if node.op_type in _CHANNEL_FIRST:
            evidence["NCHW"] = f"Standard {node.op_type} consumes input zero in NCHW order"
        elif node.op_type == "Transpose" and node.output:
            perm = next((list(a.ints) for a in node.attribute if a.name == "perm"), None)
            if perm == [0, 3, 1, 2]:
                for consumer in consumers[node.output[0]]:
                    if consumer.op_type in _CHANNEL_FIRST:
                        evidence["NHWC"] = (
                            f"Transpose [0,3,1,2] feeds standard {consumer.op_type} input zero"
                        )
                        break
    if len(evidence) == 1:
        return next(iter(evidence.items()))
    if evidence:
        return "unknown", "Input consumers imply conflicting channel positions"
    return "unknown", "No recognized operator establishes a channel position"


def _uses_external_data(message):
    # Includes sparse initializers, subgraphs, tensors in attributes and local functions.
    if isinstance(message, TensorProto):
        return message.data_location == TensorProto.EXTERNAL or bool(message.external_data)
    for field, value in message.ListFields():
        if field.message_type is None:
            continue
        children = (value,) if isinstance(value, Message) else value
        if any(_uses_external_data(child) for child in children):
            return True
    return False


def inspect_model(path, *, graph_summary=False):
    """Return JSON-friendly graph metadata. None means unknown rank or dimension."""
    try:
        model = onnx.load_model(str(Path(path)), format="protobuf", load_external_data=False)
    except (OSError, DecodeError, ValueError) as error:
        raise ValueError(f"Cannot read ONNX model {path}: {error}") from error
    if not model.HasField("graph") or not model.graph.output:
        raise ValueError("ONNX model must contain a graph with at least one output")
    graph = model.graph
    initializers = {tensor.name for tensor in graph.initializer}
    initializers.update(tensor.values.name for tensor in graph.sparse_initializer)
    consumers = defaultdict(list)
    for node in graph.node:
        if node.domain in ("", "ai.onnx") and node.input:
            consumers[node.input[0]].append(node)

    inputs = []
    for value in graph.input:
        if value.name in initializers:
            continue
        info = _tensor_info(value)
        info["layout"], info["layout_reason"] = _input_layout(info, consumers)
        inputs.append(info)
    result = {
        "ir_version": model.ir_version,
        "opsets": {item.domain or "ai.onnx": item.version for item in model.opset_import},
        "inputs": inputs,
        "outputs": [_tensor_info(value) for value in graph.output],
        "external_data": _uses_external_data(model),
    }
    if graph_summary:
        counts = Counter(f"{n.domain}::{n.op_type}" if n.domain not in ("", "ai.onnx") else n.op_type
                         for n in graph.node)
        result["graph"] = {
            "nodes": len(graph.node), "operators": len(counts),
            "initializers": len(initializers),
            "initializer_elements": sum(prod(t.dims) for t in graph.initializer)
            + sum(prod(t.values.dims) for t in graph.sparse_initializer),
            "histogram": [{"op": op, "count": count} for op, count in counts.most_common(40)],
        }
    if any(n.op_type in ("LayerNormalization", "Softsign") for n in graph.node):
        from .graph_patch import inspect_nodes
        result["preflight"] = inspect_nodes(model)
    if any(p.key == "rknn_bridge.adapted_from" for p in model.metadata_props):
        result["adapted"] = True
    for p in model.metadata_props:
        if p.key == "rknn_bridge.cpu_tail":
            result["partition"] = p.value
    return result
