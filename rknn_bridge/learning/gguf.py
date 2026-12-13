"""Read the bounded GGUF directory of a trusted, local text model. No tensor decoding."""

import struct
from pathlib import Path

MAX_DIRECTORY = 128 * 1024 * 1024
MAX_ARRAY = 1_000_000
MAX_TENSORS = 150_000
MAX_VOCAB = 524288
MAX_WIDTH = 16384
R1_MARKERS = {s.encode("utf8") for s in ("<｜User｜>", "<｜Assistant｜>", "<｜begin▁of▁sentence｜>")}
FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class _Directory:
    def __init__(self, stream, size):
        self.stream = stream
        self.limit = min(size, MAX_DIRECTORY)

    def read(self, n, *, skip=False):
        if n < 0 or self.stream.tell() + n > self.limit:
            raise ValueError("GGUF 文件不完整或目录超过 128 MiB。")
        if skip:
            self.stream.seek(n, 1)
            return None
        raw = self.stream.read(n)
        if len(raw) != n:
            raise ValueError("截断的 GGUF 元数据。")
        return raw

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self, limit=4096, *, skip=False):
        length = self.number("Q")
        if length > limit:
            raise ValueError("GGUF 字符串长度异常。")
        return self.read(length, skip=skip)

    def value(self, kind, key):
        if kind in FORMATS:
            return self.number(FORMATS[kind])
        if kind == 8:
            keep = key in {"general.architecture", "general.type", "tokenizer.ggml.model"}
            raw = self.string(256 if keep else 16 * 1024 * 1024, skip=not keep)
            return raw.decode("utf8") if keep else None
        if kind != 9:
            raise ValueError("GGUF 元数据类型不受支持。")
        sub = self.number("I")
        count = self.number("Q")
        if count > MAX_ARRAY or sub not in (*FORMATS, 8):
            raise ValueError("GGUF 数组长度或类型不受支持。")
        if key == "tokenizer.ggml.tokens":
            if sub != 8 or not 2 <= count <= MAX_VOCAB:
                raise ValueError("GGUF 词表格式或数量异常。")
            ids = {}
            markers = set()
            for i in range(count):
                token = self.string(1024 * 1024)
                if token in (b"A", b"B"):
                    ids[token] = i if token not in ids else None
                if token in R1_MARKERS:
                    markers.add(token)
            return count, ids.get(b"A"), ids.get(b"B"), markers == R1_MARKERS
        if sub == 8:
            for _ in range(count):
                self.string(1024 * 1024, skip=True)
        else:
            self.read(count * struct.calcsize("<" + FORMATS[sub]), skip=True)
        return None


def inspect_file(path):
    """Return dimensions and token IDs only. Full checksums and a native probe are separate."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        reader = _Directory(stream, size)
        if reader.read(4) != b"GGUF" or reader.number("I") not in (2, 3):
            raise ValueError("需要单文件、小端 GGUF v2 或 v3 的本地模型。")
        tensors, fields = reader.number("Q"), reader.number("Q")
        if not 1 <= tensors <= MAX_TENSORS or not 1 <= fields <= 8192:
            raise ValueError("GGUF 张量或元数据计数异常。")
        meta = {}
        for _ in range(fields):
            name = reader.string(1024).decode("utf8")
            if name in meta:
                raise ValueError("GGUF 元数据键重复。")
            meta[name] = reader.value(reader.number("I"), name)
        arch = meta.get("general.architecture")
        if not arch or not isinstance(arch, str) or meta.get("general.type", "model") != "model":
            raise ValueError("需要完整的 GGUF 底座，不能选择适配器文件。")
        if meta.get("split.count", 1) != 1:
            raise ValueError("不支持分片 GGUF，请先在本机合并为单个文件。")
        width = meta.get(arch + ".embedding_length")
        table = meta.get("tokenizer.ggml.tokens")
        if type(width) is not int or not 16 <= width <= MAX_WIDTH or not isinstance(table, tuple):
            raise ValueError("缺少可识别的 GGUF 文本维度或词表。")
        vocab, yes, no, deepseek = table
        shapes = {}
        maximum = 0
        for _ in range(tensors):
            name = reader.string(1024)
            ndim = reader.number("I")
            if not 1 <= ndim <= 4 or name in shapes:
                raise ValueError("GGUF 张量维度异常或重名。")
            dimensions = tuple(reader.number("Q") for _ in range(ndim))
            if not all(0 < d < 2**40 for d in dimensions):
                raise ValueError("GGUF 张量维度越界。")
            reader.number("I")  # ggml type, checked by the actual engine
            maximum = max(maximum, reader.number("Q"))
            shapes[name] = dimensions
        alignment = meta.get("general.alignment", 32)
        if type(alignment) is not int or not 1 <= alignment <= 65536 or alignment & (alignment - 1):
            raise ValueError("GGUF 对齐参数异常。")
        offset = stream.tell() + (-stream.tell() % alignment)
        if offset + maximum >= size:
            raise ValueError("GGUF 张量偏移超出文件。")
    if shapes.get(b"token_embd.weight") != (width, vocab):
        raise ValueError("输入词嵌入与 GGUF 声明的宽度或词表不符。")
    output = shapes.get(b"output.weight")
    if output is not None and output != (width, vocab):
        raise ValueError("输出层与 GGUF 声明的宽度或词表不符。")
    return {
        "architecture": arch,
        "width": width,
        "vocab": vocab,
        "yes": yes,
        "no": no,
        "untied": output is not None,
        "deepseek": deepseek,
        "tokenizer": meta.get("tokenizer.ggml.model"),
    }
