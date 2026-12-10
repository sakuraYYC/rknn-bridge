"""Prepare a fixed one-second waveform and a reproducible RKNN energy-model demo."""

import os
import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper

from .dataset import _publish, _staging_path


RATE = 16000
SHAPE = (1, 1, 50, 320)


def voice_tensor(source, output, start=0):
    """Read 50 consecutive 20 ms frames, scaled to [-1, 1)."""
    if start < 0 or Path(output).suffix.lower() != ".npy":
        raise ValueError("起始样点须非负，输出须为 .npy。")
    try:
        with wave.open(str(source), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                raise ValueError("演示模型需要 16 kHz 单声道 PCM16 WAV。")
            if start + RATE > wav.getnframes():
                raise ValueError("从起始样点算起需要至少一秒的完整音频。")
            wav.setpos(start)
            pcm = wav.readframes(RATE)
    except (wave.Error, EOFError) as exc:
        raise ValueError("无法读取 PCM WAV 文件。") from exc
    if len(pcm) != RATE * 2:
        raise ValueError("WAV 数据不完整。")
    values = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768)
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(f"输出文件已存在：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, staging = tempfile.mkstemp(dir=output.parent, suffix=".npy")
    try:
        with os.fdopen(fd, "wb") as stream:
            np.save(stream, values.reshape(SHAPE), allow_pickle=False)
        if os.name == "nt":
            os.rename(staging, output)
        else:
            os.link(staging, output)
    finally:
        Path(staging).unlink(missing_ok=True)
    return output


def _energy_model():
    signal = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, SHAPE)
    energy = helper.make_tensor_value_info("energy", TensorProto.FLOAT, [1, 1, 50, 1])
    nodes = [helper.make_node("Mul", ["waveform", "waveform"], ["power"]),
             helper.make_node("ReduceMean", ["power"], ["energy"], axes=[3], keepdims=1)]
    graph = helper.make_graph(nodes, "frame_mean_square", [signal], [energy])
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    checker.check_model(model)
    return model


def create_voice_demo(output):
    destination = Path(output).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(f"演示目录已存在：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = _staging_path(destination.parent)
    stage.mkdir()
    try:
        (stage / "energy.onnx").write_bytes(_energy_model().SerializeToString())
        t = np.arange(RATE) / RATE
        names = []
        for i, gain in enumerate([0.12, 0.3, 0.6, 0.85, 1.25, 0.45, 0.72, 1.15]):
            signal = np.sin(2 * np.pi * (220 + 45 * i) * t) * gain
            signal[:RATE // 5] = 0
            pcm = np.clip(np.rint(signal * 32768), -32768, 32767).astype("<i2")
            name = f"tone-{i+1}"
            wav_path = stage / (name + ".wav")
            with wave.open(str(wav_path), "wb") as wav:
                wav.setparams((1, 2, RATE, RATE, "NONE", "not compressed"))
                wav.writeframes(pcm.tobytes())
            names.append(name + ".npy")
            voice_tensor(wav_path, stage / names[-1])
        for manifest, rows in (("dataset.txt", names[:6]), ("validation.txt", names[6:])):
            (stage / manifest).write_text("\n".join(rows) + "\n", encoding="ascii", newline="\n")
        _publish(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination / "energy.onnx"
