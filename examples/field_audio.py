"""Deterministic, one-second energy test and three audio batches. No microphone needed."""

import argparse
from pathlib import Path
import wave

import numpy as np

from rknn_bridge.recipe import write_json_new
from rknn_bridge.voice_demo import create_voice_demo, RATE, SHAPE


def prepare(folder):
    create_voice_demo(folder)
    recipe = write_json_new(folder / "ptq.json", dict(schema_version=1, model="energy.onnx", target="rk3588",
                                                      dataset="dataset.txt", quant_mode="ptq"))
    t = np.arange(RATE) / RATE
    names = []
    for i in range(5):
        signal = np.sin(2 * np.pi * (439 + 36 * i) * t) * (.2 + .14 * i)
        values = np.rint(signal * 32768).astype("float32") / np.float32(32768)
        names.append(f"hold-{i}.npy")
        np.save(folder / names[-1], values.reshape(SHAPE), allow_pickle=False)
    (folder / "holdout.txt").write_text("\n".join(names) + "\n", encoding="ascii")
    # Use a near-full-scale square wave as a controlled distribution shift.
    for name, signal in (("held", np.sin(2 * np.pi * 497 * np.arange(RATE) / RATE) * .453),
                         ("clipped", np.sign(np.sin(2 * np.pi * 485 * np.arange(RATE) / RATE)) * .995),
                         ("clipped-2", np.sign(np.sin(2 * np.pi * 571 * np.arange(RATE) / RATE)) * .98)):
        with wave.open(str(folder / f"{name}.wav"), "wb") as audio:
            audio.setparams((1, 2, RATE, RATE, "NONE", "not compressed"))
            audio.writeframes(np.rint(signal * 32768).astype("<i2").tobytes())
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--run", action="store_true", help="Run four builds including independent confirmation")
    args = parser.parse_args()
    folder = args.output
    recipe = prepare(folder)
    print(recipe)
    if args.run:
        from rknn_bridge.tuning import tune
        study = tune(recipe, folder / "validation.txt", folder / "search", holdout=folder / "holdout.txt",
                     max_rmse=["energy=0.01"], budget=4,
                     preprocess=Path(__file__).with_name("preprocess") / "frame-energy.json")
        print(study["decision"]["status"])
        if study["decision"]["status"] != "confirmed":
            raise SystemExit(3)


if __name__ == "__main__":
    main()
