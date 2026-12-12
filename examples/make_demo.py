"""Create a small, deterministic ONNX model for an RKNN Bridge smoke test."""

import argparse
from pathlib import Path

import sys

# Allow standalone use directly from the checkout.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rknn_bridge.demo import make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("demo.onnx"))
    parser.add_argument("--branched", action="store_true", help="Add a second head for selective quantization.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    model = make_model(branched=args.branched)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as output:
        output.write(model.SerializeToString())
    print(args.output)


if __name__ == "__main__":
    main()
