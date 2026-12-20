"""Reproduce the two RK3588 Qwen experiments or audit an existing run.

Run from the repository root. Use a dedicated Python 3.10+ environment with
the project's dependencies and a local linux/amd64 RKLLM 1.3.1 Docker image.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

IMAGE = "rknn-bridge/rkllm:1.3.1"
SOURCE = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
EXPECTED = "ae2221faf59e83b4f5f7629f906e6866eac1c971d42f738f1dbc51fb8c2bc198"
CAL = Path("examples/rkllm/calibration.json")
TEST = Path("examples/rkllm/confirmation/holdout.json")
PREVIOUS = Path("examples/rkllm/holdout.json")
PLAN = Path("examples/rkllm/confirmation/plan.json")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def execute(*command):
    print(">", subprocess.list2cmdline(list(map(str, command))), flush=True)
    subprocess.run(command, check=True)


def run(*args):
    execute(sys.executable, "-E", "-B", "-X", "utf8", "-m", "rknn_bridge", *args)


def read(path):
    return json.loads(path.read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description="复现 Qwen2.5 0.5B 的两档 RK3588 量化实验。")
    parser.add_argument("--model", type=Path, required=True, help="本地原始 HF 文件夹")
    parser.add_argument("--out", type=Path, required=True, help="新输出根目录，或要复核的 PC 目录")
    parser.add_argument("--verify", action="store_true", help="校验现有目录和两档二进制，不编译或安装")
    parser.add_argument("--kit", type=Path, help="可选，使用指定的 0.17.0 dual TAR 生成 USB 单文件")
    args = parser.parse_args(argv)
    require(Path("rknn_bridge/sdk_llm.py").is_file() and PLAN.is_file(), "请先进入 RKNN Bridge 仓库根目录。")
    require(not (args.verify and args.kit), "--verify 仅复核，无须 --kit。")
    model = args.model.resolve(strict=True)
    base = args.out.resolve()
    study = base / "experiment"
    report = study / "rkllm.json"
    delivery = base / "rk3588"
    data = ["--calibration", CAL, "--holdout", TEST]
    options = ["--target", "rk3588", "--quantized-dtype", "w8a8", "--num-npu-core", "3",
               "--max-context", "512", "--hybrid-rate", "0", "--hybrid-rate", "0.5", "--budget", "2"]
    require(sha(model / "model.safetensors") == SOURCE, "此脚本仅复现指定的 Qwen2.5 0.5B 原始权重。")
    run("rkllm-inspect", model, *options)
    if not args.verify:
        require(not base.exists(), "输出路径已存在，请换新目录或加 --verify。")
        if args.kit:
            require(args.kit.is_file(), "请指定已核对的双引擎 TAR。")
        platform = subprocess.check_output(
            ["docker", "image", "inspect", IMAGE, "--format", "{{.Os}}/{{.Architecture}}"], text=True)
        require(platform.strip() == "linux/amd64", "需要已安装的 linux/amd64 转换镜像。")
        run("rkllm", model, *options, *data, "--max-ppl", "60",
            "--min-agreement", "0.90", "-o", study)
    require(read(study / "plan.json") == read(PLAN), "本轮计划或数据指纹与原始实验不符。")
    run("check-rkllm", report, *data, "--previous-holdout", PREVIOUS, "--model", model,
        "--artifacts", study, *([] if args.verify else ["-o", base / "audit.json"]))
    result = read(report)
    require("L01" in result["accepted"], "L01 未过线，不进行装配。")
    if not args.verify:
        run("rkllm-ship", report, "--trial", "L01", "--model", model, *data, "-o", delivery)
    run("check-rkllm-package", delivery)
    require(read(delivery / "rkllm.json") == result and read(delivery / "stamp.json")["trial"] == "L01",
            "独立包与实验记录不一致。")
    require(sha(delivery / "model.rkllm") == EXPECTED, "模型通过门槛但与 0.17.0 的冻结版本不一致，请单独评估。")
    print("PC 验收与模型指纹核对通过。未进行板上推理。", flush=True)
    if args.kit:
        execute(sys.executable, "-E", "-B", "-X", "utf8", Path(__file__).with_name("build_usb.py"),
                "--kit", args.kit, "--pc", delivery, "-o", base / "USB")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"停止。{exc}")
