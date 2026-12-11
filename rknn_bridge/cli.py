import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .dataset import choose_images, create_dataset
from .inspect_model import inspect_model
from .plan import make_plan
from .profiles import PROFILES
from .recipe import read_recipe, save_recipe, write_json_new
from .runner import convert, list_layers
from .wizard import quantize


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rknn-bridge", description="读取 ONNX 并按目标芯片选择 RKNN 编译器。")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("targets", help="显示芯片、SDK 和版本")
    lab = sub.add_parser("voice-lab", help="启动录音对比、量化报告和诊断问答工作台及 HTTP API")
    lab.add_argument("--port", type=int, default=8765, help="本机监听端口，0 表示自动分配")
    lab.add_argument("--model", help="问答使用的本地 Ollama 模型名，默认取 RKNN_LAB_OLLAMA_MODEL")
    tool = lab.add_mutually_exclusive_group()
    tool.add_argument("--probe", type=Path, help="已编译的 rknn-audio-probe 路径")
    tool.add_argument("--build", action="store_true", help="启动前用 CMake 构建 C++ 探针")
    lab.add_argument("--build-dir", type=Path, default=Path("build/voice"), help="CMake 构建目录")
    demo = sub.add_parser("voice-demo", help="生成帧能量 ONNX、WAV、校准集与独立验证集")
    demo.add_argument("-o", "--output", type=Path, required=True, help="新的演示目录")
    tensor = sub.add_parser("voice-tensor", help="取一秒 PCM16 录音，生成帧能量模型所需 NPY")
    tensor.add_argument("wav", type=Path)
    tensor.add_argument("-o", "--output", type=Path, required=True)
    tensor.add_argument("--start-sample", type=int, default=0, help="从 0 起算的起始样点")
    inspect = sub.add_parser("inspect", help="查看模型输入、输出、维度和布局依据")
    inspect.add_argument("model", type=Path)
    ds = sub.add_parser("dataset", help="从图片或目录创建可复用的单输入校准集")
    ds.add_argument("sources", type=Path, nargs="*", help="图片或目录，可多选；省略时打开文件选择器")
    ds.add_argument("-o", "--output", type=Path, required=True, help="新建校准集目录")
    ds.add_argument("--limit", type=int, help="最多选取的不同图片数量")
    ds.add_argument("--seed", type=int, default=0, help="抽样种子，默认 0")
    ds.add_argument("--validation-count", type=int, default=0, metavar="N",
                    help="另留 N 张内容不同的图片，生成 validation.txt")
    replay = sub.add_parser("replay", help="重新读取 JSON 配置和模型，用相同设置转换")
    replay.add_argument("recipe", type=Path)
    replay.add_argument("-o", "--output", type=Path, help="输出路径，默认与配置文件同名，扩展名为 .rknn")
    ev = sub.add_parser("evaluate", help="对照 ONNX 评估 Toolkit2 输出误差")
    ev.add_argument("recipe", type=Path, help="待评估的 JSON 配置")
    ev.add_argument("--validation", type=Path, required=True, help="独立验证集清单")
    ev.add_argument("--against", type=Path, help="在同一批输入上额外评估一份基线配置")
    ev.add_argument("--resize", action="store_true", help="允许按模型尺寸对验证图片做双线性拉伸")
    ev.add_argument("-o", "--output", type=Path, help="保存 JSON 报告，默认将 JSON 写到标准输出")
    check = sub.add_parser("check-report", help="离线检查评估报告，超出指定误差时返回退出码 3")
    check.add_argument("report", type=Path)
    check.add_argument("--max-rmse", action="append", default=[], metavar="OUTPUT=LIMIT", help="逐输出绝对 RMSE 上限")
    check.add_argument("--max-rmse-delta", action="append", default=[], metavar="OUTPUT=LIMIT",
                       help="当前 RMSE 减去基线 RMSE 的上限")
    check.add_argument("--require-disjoint", action="store_true", help="要求校准集与验证集整组样本按内容无重叠")
    for name, help_text in [("plan", "检查参数并打印转换计划"), ("convert", "编译并写入 RKNN 文件"),
                            ("layers", "用实际 SDK 列出可选择精度的层"),
                            ("quantize", "交互式选图、选择量化方式和模型分支")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("model", type=Path)
        p.add_argument("--target", default=os.environ.get("RKNN_TARGET"), help="芯片型号，默认取 RKNN_TARGET")
        p.add_argument("--shape", action="append", default=[], metavar="NAME=DIM,...",
                       help="按原始轴顺序固定动态输入，可重复指定")
        p.add_argument("--dataset", type=Path, help="量化校准样本清单")
        p.add_argument("--mean", help="按输入顺序指定各通道均值，例如 [[0,0,0]]")
        p.add_argument("--std", help="按输入顺序指定各通道标准差，例如 [[255,255,255]]")
        if name != "quantize":
            p.add_argument("--algorithm", help="校准算法，如 normal、mmse、kl_divergence")
            p.add_argument("--granularity", help="量化粒度，如 Toolkit2 的 channel、layer")
            p.add_argument("--dtype", help="基础量化类型，如 Toolkit2 的 w8a8")
        if name in {"plan", "convert"}:
            p.add_argument("--quant-mode", choices=("auto", "none", "ptq", "hybrid"), default="auto",
                           help="auto 维持按是否提供校准清单决定的行为")
            group = p.add_mutually_exclusive_group()
            group.add_argument("--keep-layer", action="append", default=[],
                               help="选中层用高精度；可重复，支持以 * 结尾的检测头前缀")
            group.add_argument("--quantize-layer", action="append", default=[],
                               help="选中层用基础量化，其余候选层用高精度；可重复，支持前缀*")
        if name in {"convert", "quantize"}:
            p.add_argument("-o", "--output", type=Path, help="生成的 .rknn 路径")
        if name != "layers":
            p.add_argument("--save-recipe", type=Path, metavar="FILE.json", help="保存可编辑、可复用的转换设置")
    args = parser.parse_args(argv)
    try:
        if args.command == "voice-lab":
            from .lab_server import serve
            if not 0 <= args.port <= 65535:
                raise ValueError("端口须在 0 到 65535 之间。")
            probe = args.probe
            if args.build:
                source = Path(__file__).with_name("native_audio")
                subprocess.run(["cmake", "-S", str(source), "-B", str(args.build_dir),
                                "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF"], check=True)
                subprocess.run(["cmake", "--build", str(args.build_dir), "--config", "Release"], check=True)
            if probe is None:
                name = "rknn-audio-probe.exe" if os.name == "nt" else "rknn-audio-probe"
                probe = next((p for p in (args.build_dir / "Release" / name, args.build_dir / name)
                              if p.is_file()), None)
            serve(port=args.port, probe=probe, model=args.model)
            return 0
        if args.command == "voice-demo":
            from .voice_demo import create_voice_demo
            print(create_voice_demo(args.output))
            return 0
        if args.command == "voice-tensor":
            from .voice_demo import voice_tensor
            print(voice_tensor(args.wav, args.output, args.start_sample))
            return 0
        if args.command == "check-report":
            from .report_checks import check_report
            checked = check_report(args.report, args.max_rmse, args.max_rmse_delta, args.require_disjoint)
            print(json.dumps(checked, indent=2, ensure_ascii=False, allow_nan=False))
            return 0 if checked["passed"] else 3
        if args.command == "dataset":
            paths = args.sources or choose_images()
            if not paths:
                raise ValueError("已取消选择图片。")
            manifest = create_dataset(paths, args.output, limit=args.limit, seed=args.seed,
                                      validation_count=args.validation_count)
            if args.validation_count:
                print(f"验证集：{manifest.with_name('validation.txt')}", file=sys.stderr)
            print(manifest)
            return 0
        if args.command == "quantize":
            quantize(args)
            return 0
        if args.command == "replay":
            plan, samples = read_recipe(args.recipe)
            output = args.output or args.recipe.with_suffix(".rknn")
            print(convert(plan, samples, output))
            return 0
        if args.command == "evaluate":
            from .assessment import assess
            if args.output and os.path.lexists(args.output):
                raise FileExistsError(f"报告已存在，请用 -o 指定新文件：{args.output}")
            report = assess(args.recipe, args.validation, against=args.against, resize=args.resize)
            for label, scheme in (("当前配置", report["candidate"]), ("基线配置", report.get("baseline"))):
                if scheme and scheme["validation_rows_matching_calibration_content"]:
                    count = scheme["validation_rows_matching_calibration_content"]
                    print(f"{label}有 {count} 组验证样本与校准样本内容相同。", file=sys.stderr)
            if args.output:
                result_path = write_json_new(args.output, report)
                for item in report["candidate"]["outputs"]:
                    print(f"{item['name']}  MAE={item['mae']:.6g}  RMSE={item['rmse']:.6g}  "
                          f"最大单样本 MAE 对应第 {item['worst_sample']} 组验证样本", file=sys.stderr)
                for diff in report.get("candidate_minus_baseline", []):
                    print(f"{diff['name']}  RMSE 相对基线变化 {diff['rmse_delta']:+.6g}", file=sys.stderr)
                print(result_path)
            else:
                print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "targets":
            result = {chip: f"{p.family} {p.version}" for chip, p in sorted(PROFILES.items())}
        elif args.command == "inspect":
            result = inspect_model(args.model)
        else:
            if not args.target:
                raise ValueError("请指定 --target 芯片名或设置 RKNN_TARGET。可用 targets 查看型号。")
            listing = args.command == "layers"
            plan, samples = make_plan(args.model, args.target, args.shape, args.dataset, args.mean, args.std,
                                      mode="hybrid" if listing else args.quant_mode, algorithm=args.algorithm,
                                      granularity=args.granularity, dtype=args.dtype,
                                      keep_layers=() if listing else args.keep_layer,
                                      quantize_layers=() if listing else args.quantize_layer)
            if not listing and args.save_recipe:
                saved = save_recipe(args.save_recipe, plan, args.dataset)
                print(f"转换配置：{saved}", file=sys.stderr)
            if args.command == "convert":
                if plan["quant_mode"] == "hybrid" and not (args.keep_layer or args.quantize_layer):
                    raise ValueError("请先用 layers 查看候选层，再传 --keep-layer 或 --quantize-layer。")
                suffix = f".{args.quant_mode}" if args.quant_mode in {"ptq", "hybrid"} else ""
                output = args.output or args.model.with_suffix(f".{plan['target']}{suffix}.rknn")
                print(f"{plan['target']} → {plan['family']} {plan['version']}", file=sys.stderr)
                for note in plan.get("notes", []):
                    print(note, file=sys.stderr)
                print(convert(plan, samples, output))
                return 0
            result = list_layers(plan, samples) if listing else plan
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"rknn-bridge: {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("输入已结束，操作已取消。", file=sys.stderr)
        return 130
