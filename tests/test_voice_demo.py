import wave
from pathlib import Path

import numpy as np
import pytest
from onnx.reference import ReferenceEvaluator

from rknn_bridge.cli import main
from rknn_bridge.voice_demo import create_voice_demo, voice_tensor


def test_demo_matches_analytical_energy(tmp_path):
    folder = tmp_path / "demo"
    assert main(["voice-demo", "-o", str(folder)]) == 0
    graph = ReferenceEvaluator(str(folder / "energy.onnx"))
    rows = (folder / "dataset.txt").read_text().splitlines()
    validation = (folder / "validation.txt").read_text().splitlines()
    assert len(rows) == 6 and len(validation) == 2 and set(rows).isdisjoint(validation)
    for name in validation:
        x = np.load(folder / name)
        with wave.open(str(folder / Path(name).with_suffix(".wav")), "rb") as wav:
            pcm = np.frombuffer(wav.readframes(16000), dtype="<i2").astype(float)
        expected = np.mean((pcm.reshape(50, 320) / 32768) ** 2, axis=1)
        output, = graph.run(None, {"waveform": x})
        np.testing.assert_allclose(output.ravel(), expected, rtol=1e-6)
    with pytest.raises(FileExistsError):
        create_voice_demo(folder)


def test_wav_clip_offset_and_no_clobber(tmp_path):
    wav_path, output = tmp_path / "in.wav", tmp_path / "window.npy"
    signal = np.arange(-8001, 8000, dtype="<i2")
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, 16000, signal.size, "NONE", "not compressed"))
        wav.writeframes(signal.tobytes())
    assert main(["voice-tensor", str(wav_path), "--start-sample", "1", "-o", str(output)]) == 0
    x = np.load(output)
    assert x.shape == (1, 1, 50, 320) and x.dtype == np.float32
    np.testing.assert_array_equal(x.ravel() * 32768, signal[1:])
    with pytest.raises(FileExistsError):
        voice_tensor(wav_path, output)
    with pytest.raises(ValueError, match="一秒"):
        voice_tensor(wav_path, tmp_path / "short.npy", start=2)
