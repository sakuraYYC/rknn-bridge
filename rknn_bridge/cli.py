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


def run():
    """Keep JSON and diagnostics UTF-8 when a Windows shell redirects output."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    return main()


def main(argv=None):
    from . import __version__
    parser = argparse.ArgumentParser(prog="rknn-bridge", description="读取 ONNX 并按目标芯片选择 RKNN 编译器。")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    from .studio import commands
    commands.register(sub)
    from . import experiment_cli
    experiment_cli.register(sub)
    from .learning import commands as learning_cli
    learning_cli.register(sub)
    sub.add_parser("targets", help="显示芯片、SDK 和版本")
    lab = sub.add_parser("voice-lab", help="启动精度实验、录音对比、量化报告、知识库问答及本地 HTTP API")
    lab.add_argument("--port", type=int, default=8765, help="本机监听端口，0 表示自动分配")
    lab.add_argument("--model", help="问答使用的本地 Ollama 模型名，默认取 RKNN_LAB_OLLAMA_MODEL")
    kb = sub.add_parser("knowledge", help="查看本地索引或检索手册和案例，不调用大模型")
    kb.add_argument("query", nargs="?", help="检索词，省略时打印文档清单和指纹")
    kb.add_argument("--top-k", type=int, default=3, help="返回 1 到 8 个检索片段")
    kb.add_argument("--schema", action="store_true", help="输出 ask 响应的 JSON Schema")
    note = sub.add_parser("case-note", help="将搜索或评估结果保存为知识库案例")
    note.add_argument("study", type=Path, help="tune 生成的 study.json 或 evaluate 生成的报告")
    note.add_argument("--report", action="store_true", help="从 evaluate 报告重算并导出，不保存原始预测清单")
    note.add_argument("--name", help="便于检索的案例名，如 Cedar17，默认按记录指纹命名")
    note.add_argument("-o", "--output", type=Path, required=True, help="写入新文件，如 notes/cedar.case.md")
    ask = sub.add_parser("ask", help="离线检索、结构化问答或对已有搜索实验进行只读分析")
    ask.add_argument("question")
    ask.add_argument("-o", "--output", type=Path, help="将回答另存为新的 UTF-8 JSON 文件")
    ask.add_argument("--model", help="本机 Ollama 模型名，默认取 RKNN_LAB_OLLAMA_MODEL")
    ask.add_argument("--require-llm", action="store_true", help="无法使用大模型时返回退出码 4")
    check = sub.add_parser("check-answer", help="用原始问题和本地资料复核已有答案，不调用大模型")
    check.add_argument("answer", type=Path, help="来自 ask 或工作台的回答 JSON")
    check.add_argument("--question", required=True, help="生成回答时使用的原问题")
    check.add_argument("--require-llm", action="store_true", help="拒绝检索、规则和降级记录")
    from .study_assistant import TOOL_LABELS
    from .record_tools import TOOLS
    check.add_argument("--expect-operation", choices=[*TOOL_LABELS, *TOOLS], help="要求实验分析选择指定操作")
    registry = sub.add_parser("library", help="列出实测案例与本机实验记录编号")
    for p in (lab, ask, check, registry):
        p.add_argument("--library", type=Path, default=os.environ.get("RKNN_LAB_LIBRARY") or None,
                       help="只读加载本机实验库根目录")
    for p in (ask, check):
        scope = p.add_mutually_exclusive_group()
        scope.add_argument("--study", type=Path, help="可选的 tune 实验记录")
        scope.add_argument("--record", help="library 命令列出的实测案例编号")
        scope.add_argument("--report", type=Path, help="从 evaluate 报告读取漂移或新增错例证据")
        p.add_argument("--report-output", help="与工作台的单输出选择一致，须配合 --report")
        scope.add_argument("--digits", type=str, metavar="SCALE", help="分析内置手写数字实测，选 1 到 128 的 2 的幂")
    for p in (lab, kb, ask, check):
        p.add_argument("--knowledge-dir", type=Path, default=os.environ.get("RKNN_LAB_KNOWLEDGE_DIR") or None,
                       help="加载本地 Markdown、TXT 和文字 PDF，默认取 RKNN_LAB_KNOWLEDGE_DIR")
    tool = lab.add_mutually_exclusive_group()
    tool.add_argument("--probe", type=Path, help="已编译的 rknn-audio-probe 路径")
    tool.add_argument("--build", action="store_true", help="启动前用 CMake 构建 C++ 探针")
    lab.add_argument("--build-dir", type=Path, default=Path("build/voice"), help="CMake 构建目录")
    demo = sub.add_parser("voice-demo", help="生成帧能量 ONNX、WAV、校准集与独立验证集")
    cle = sub.add_parser("equalize", help="按 2 的幂均衡 ReLU 两侧权重，逐样本验证浮点输出后导出新 ONNX")
    cle.add_argument("model", type=Path, help="静态输入的单文件 ONNX")
    cle.add_argument("--validation", type=Path, required=True, help="只用于验证完全一致的 ONNX 输入清单")
    cle.add_argument("--resize", action="store_true", help="允许图片按模型尺寸双线性拉伸")
    cle.add_argument("-o", "--output", type=Path, required=True, help="保存新 ONNX 和复核 JSON 的新目录")
    demo.add_argument("-o", "--output", type=Path, required=True, help="新的演示目录")
    precision = sub.add_parser("tune-demo", help="复现双输出 RK3588 混合精度实验")
    precision.add_argument("-o", "--output", type=Path, required=True, help="新的演示目录")
    precision.add_argument("--prepare-only", action="store_true", help="只生成数据和基线配方，无需 Docker")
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
    ds.add_argument("--holdout-count", type=int, default=0, metavar="N",
                    help="另外预留 N 张独立复核图，生成 holdout.txt")
    ds.add_argument("--dedup", choices=("bytes", "pixels"), default="bytes",
                    help="按原始文件字节或解码后的 8 位 RGB 像素去重")
    tune = sub.add_parser("tune", help="按编译预算搜索混合精度分支，导出达标配方与模型")
    tune.add_argument("recipe", type=Path, help="带校准集的 Toolkit2 PTQ 基线配方")
    tune.add_argument("--validation", type=Path, required=True, help="用于选优的验证清单")
    tune.add_argument("--holdout", type=Path, help="仅用于最终复核的独立清单，占用一次编译预算")
    tune.add_argument("--budget", type=int, default=8, help="总编译次数上限，含基线、失败尝试和可选复核")
    tune.add_argument("--holdout-labels", type=Path, help="冻结后再评估的留出分类标签，默认不允许新错")
    tune.add_argument("--max-new-errors", type=int, help="允许的留出集新增错误数，相对 ONNX")
    tune.add_argument("--strategy", choices=("sensitivity", "greedy"), default="sensitivity",
                      help="sensitivity 先组合对未达标输出影响大的分支，greedy 按单组达标程度排序")
    tune.add_argument("--group", action="append", default=[], help="分支名或前缀*，可重复，省略时按 SDK 层名分组")
    tune.add_argument("--adapt", action="store_true", help="在搜索前强制运行受支持的图适配和浮点对照")
    tune.add_argument("--preprocess", type=Path, help="冻结 prepare-media 使用的前处理合同")
    tune.add_argument("--learning-store", type=Path, help="使用该学习库已启用的 Qwen 适配器排序首个双组")
    tune.add_argument("--resize", action="store_true", help="允许拉伸验证与复核图片，校准须与 SDK 预处理一致")
    tune.add_argument("-o", "--output", type=Path, required=True, help="新的实验目录")
    review = sub.add_parser("review-study", help="离线复算混合精度实验，变更条件仅用于预览")
    review.add_argument("study", type=Path, help="tune 生成的 study.json")
    review.add_argument("--require-confirmed", action="store_true", help="仅允许原始实验通过独立复核时返回 0")
    review.add_argument("--verify-model", type=Path, help="核对推荐 RKNN 实际字节数和 SHA-256")
    review.add_argument("--compare-strategies", type=int, metavar="N",
                        help="在完整实测空间中回放两种策略的前 N 次选择，不包含额外复核")
    for p in (tune, review):
        p.add_argument("--max-rmse", action="append", required=p is tune, metavar="OUTPUT=LIMIT",
                       help="每个输出的误差上限，可重复，复算时按名称覆盖原值")
        p.add_argument("--max-bytes", type=int, help="RKNN 文件大小上限，单位为字节")
        p.add_argument("--max-fp16-groups", type=int, help="请求保留高精度的分支数上限")
    replay = sub.add_parser("replay", help="重新读取 JSON 配置和模型，用相同设置转换")
    replay.add_argument("recipe", type=Path)
    replay.add_argument("-o", "--output", type=Path, help="输出路径，默认与配置文件同名，扩展名为 .rknn")
    ev = sub.add_parser("evaluate", help="对照 ONNX 评估 Toolkit2 输出误差")
    ev.add_argument("recipe", type=Path, help="待评估的 JSON 配置")
    ev.add_argument("--validation", type=Path, required=True, help="独立验证集清单")
    ev.add_argument("--against", type=Path, help="在同一批输入上额外评估一份基线配置")
    ev.add_argument("--class-labels", type=Path, help="按输入清单路径索引的单样本分类标签 JSON")
    ev.add_argument("--original-onnx", type=Path, help="在编译前验证改图漂移并复算三项误差")
    ev.add_argument("--export-artifacts", type=Path, help="从同一次评估编译导出带哈希和端口记录的板端对照产物")
    ev.add_argument("--resize", action="store_true", help="允许按模型尺寸对验证图片做双线性拉伸")
    ev.add_argument("-o", "--output", type=Path, help="保存 JSON 报告，默认将 JSON 写到标准输出")
    check = sub.add_parser("check-report", help="离线检查评估报告，超出指定误差时返回退出码 3")
    check.add_argument("report", type=Path)
    check.add_argument("--max-rmse", action="append", default=[], metavar="OUTPUT=LIMIT", help="逐输出绝对 RMSE 上限")
    check.add_argument("--max-end-to-end-rmse", action="append", default=[], metavar="OUTPUT=LIMIT",
                       help="逐输出约束 RKNN 相对原始 ONNX 的端到端 RMSE，需要三项漂移报告")
    check.add_argument("--max-rmse-delta", action="append", default=[], metavar="OUTPUT=LIMIT",
                       help="当前 RMSE 减去基线 RMSE 的上限")
    check.add_argument("--require-disjoint", action="store_true", help="要求校准集与验证集整组样本按内容无重叠")
    check.add_argument("--require-tensor-disjoint", action="store_true",
                       help="要求校准和验证样本按输入张量无重叠，缺少张量计数也不通过")
    check.add_argument("--min-top1", type=float, help="Top-1 准确率下限，0 到 1")
    check.add_argument("--max-top1-drop", type=float, help="相对 ONNX 的 Top-1 准确率最大降幅，0 到 1")
    check.add_argument("--min-recall", action="append", default=[], metavar="CLASS=LIMIT",
                       help="指定真实类别的召回率下限，可重复，如 5=0.98")
    check.add_argument("--max-recall-drop", action="append", default=[], metavar="CLASS=LIMIT",
                       help="指定真实类别相对 ONNX 的召回率最大降幅，可重复，如 5=0.001")
    check.add_argument("--max-abs", action="append", default=[], metavar="OUTPUT=LIMIT",
                       help="各输出中单个元素的绝对误差上限，可重复")
    check.add_argument("--max-regressions", type=int, metavar="N",
                       help="最多允许 N 个原本正确的样本变错。有对照时比较基线，否则比较 ONNX")
    check.add_argument("--max-new-errors", type=int, metavar="N", help="相对浮点 ONNX 的新增错误数上限")
    attr = sub.add_parser("attribute", help="复跑留出集平方误差最高的样本，逐分组切换精度")
    attr.add_argument("study", type=Path)
    attr.add_argument("--holdout", type=Path, required=True)
    attr.add_argument("--port", help="多输出时指定输出名")
    attr.add_argument("-o", "--output", type=Path, required=True)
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
            p.add_argument("--quant-mode", choices=("auto", "none", "ptq", "hybrid", "auto-hybrid"), default="auto",
                           help="auto 根据校准清单选择 PTQ 或不量化，auto-hybrid 使用 Toolkit2 内置自动混合量化")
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
        if args.command == "learn":
            return learning_cli.run(args)
        if getattr(args, "studio_command", False):
            return commands.run(args)
        if getattr(args, "experiment_command", False):
            try:
                return experiment_cli.run(args)
            except (KeyError, TypeError, IndexError, AttributeError, StopIteration) as exc:
                raise ValueError(f"请检查实验记录的字段和类型（{exc}）。") from exc
        if args.command == "library":
            from .library import Library
            print(json.dumps(Library(args.library).index(), ensure_ascii=False, indent=2))
            return 0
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
            serve(port=args.port, probe=probe, model=args.model, knowledge_dir=args.knowledge_dir,
                  **({"library": args.library} if args.library else {}))
            return 0
        if args.command == "case-note":
            from .case_note import case_note, report_note
            from .json_input import read_json
            from .lab_report import summarize_report
            from .recipe import write_text_new
            if not args.output.name.lower().endswith(".case.md") or args.output.name.startswith("."):
                raise ValueError("请指定以 .case.md 结尾的非隐藏文件名。")
            data = read_json(args.study)
            note = report_note(summarize_report(data), args.name) if args.report else case_note(data, args.name)
            print(write_text_new(args.output, note["markdown"]))
            return 0
        if args.command in ("ask", "knowledge", "check-answer"):
            from .json_input import read_json
            from .knowledge_base import KnowledgeBase
            knowledge = KnowledgeBase(args.knowledge_dir)
            study = benchmark = None
            if args.command != "knowledge" and (args.study is not None or args.digits is not None):
                from .study import validate_study
                if args.digits is not None:
                    from .lab_sweep import digits
                    data, benchmark, _ = digits(args.digits)
                else:
                    data = read_json(args.study)
                study = validate_study(data)
            record = None
            if getattr(args, "report", None):
                from .lab_report import summarize_report
                from .library import report_record
                record = report_record(summarize_report(read_json(args.report)), args.report_output)
            elif getattr(args, "report_output", None) is not None:
                raise ValueError("--report-output 须配合 --report 使用。")
            elif study is not None or getattr(args, "record", None):
                from .library import Library
                lib = Library(args.library)
                if args.record:
                    lib.index()
                    record = lib.get(args.record)
                else:
                    record = lib.for_study(args.question, study, benchmark)
            if record is not None:
                from .record_tools import ask_record, check_record
                if args.command == "check-answer":
                    result = check_record(record, read_json(args.answer), args.question,
                                          expect_operation=args.expect_operation, require_llm=args.require_llm)
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                    return 0 if result["passed"] else 3
                result = ask_record(record, args.question, args.model)
            elif args.command == "knowledge":
                if args.schema:
                    result = read_json(Path(__file__).with_name("lab_contract.json"))
                else:
                    result = knowledge.info() if args.query is None else knowledge.search(args.query, args.top_k)
            elif args.command == "check-answer":
                from .answer_check import check_answer
                result = check_answer(knowledge, read_json(args.answer), args.question, study=study,
                                      benchmark=benchmark, expect_operation=args.expect_operation,
                                      require_llm=args.require_llm)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0 if result["passed"] else 3
            elif study is None:
                from .rag import ask as answer
                result = answer(knowledge, args.question, args.model)
            else:
                from .study_assistant import advise
                result = advise(knowledge, args.question, study, study["limits"], args.model, benchmark=benchmark)
            if args.command == "ask" and args.output is not None:
                write_json_new(args.output, result)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
            if args.command == "ask":
                if result["status"] == "insufficient_evidence":
                    return 3
                if args.require_llm and result["mode"] != "llm":
                    return 4
            return 0
        if args.command == "equalize":
            from .equalize import equalize
            report = equalize(args.model, args.validation, args.output, resize=args.resize)
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
            return 0
        if args.command == "voice-demo":
            from .voice_demo import create_voice_demo
            print(create_voice_demo(args.output))
            return 0
        if args.command == "tune-demo":
            from .demo import create_tune_demo
            from .tuning import tune
            directory = create_tune_demo(args.output)
            if args.prepare_only:
                print(directory / "ptq.json")
                return 0
            splits = directory / "splits"
            study = tune(directory / "ptq.json", splits / "validation.txt", directory / "search",
                         holdout=splits / "holdout.txt", budget=5, max_rmse=["luma/result=0.05", "edges=5"])
            print(directory / "search" / "study.json")
            return 0 if study["decision"]["recommended"] else 3
        if args.command == "voice-tensor":
            from .voice_demo import voice_tensor
            print(voice_tensor(args.wav, args.output, args.start_sample))
            return 0
        if args.command == "check-report":
            from .report_checks import check_report
            checked = check_report(args.report, args.max_rmse, args.max_rmse_delta, args.require_disjoint,
                                   min_top1=args.min_top1, max_top1_drop=args.max_top1_drop,
                                   min_recall=args.min_recall, max_recall_drop=args.max_recall_drop,
                                   max_abs=args.max_abs, max_end_to_end_rmse=args.max_end_to_end_rmse,
                                   max_regressions=args.max_regressions, max_new_errors=args.max_new_errors,
                                   require_tensor_disjoint=args.require_tensor_disjoint)
            print(json.dumps(checked, indent=2, ensure_ascii=False, allow_nan=False))
            return 0 if checked["passed"] else 3
        if args.command == "attribute":
            from .attribution import attribute
            record = attribute(args.study, args.holdout, args.output, port=args.port)
            print(json.dumps(record, ensure_ascii=False, indent=2))
            return 0
        if args.command == "tune":
            from .tuning import tune
            study = tune(args.recipe, args.validation, args.output, max_rmse=args.max_rmse, groups=args.group,
                         budget=args.budget, max_bytes=args.max_bytes, max_fp16_groups=args.max_fp16_groups,
                         holdout=args.holdout, resize=args.resize, strategy=args.strategy,
                           holdout_labels=args.holdout_labels, max_new_errors=args.max_new_errors,
                           adapt_graph=args.adapt, preprocess=args.preprocess, learning_store=args.learning_store)
            print(f"实验记录 {args.output / 'study.json'}", file=sys.stderr)
            print(json.dumps(study["decision"], indent=2, ensure_ascii=False, allow_nan=False))
            return 0 if study["decision"]["recommended"] else 3
        if args.command == "review-study":
            from .json_input import read_json
            from .report_checks import parse_limits
            from .study import decide, validate_study, verify_model
            study = validate_study(read_json(args.study))
            limits = dict(study["limits"])
            if args.max_rmse:
                updates = parse_limits(args.max_rmse, study["trials"][0]["rmse"])
                limits["rmse"] = {**limits["rmse"], **updates}
            if args.max_bytes is not None:
                limits["bytes"] = args.max_bytes
            if args.max_fp16_groups is not None:
                limits["fp16_groups"] = args.max_fp16_groups
            result = decide(study, limits)
            if args.compare_strategies is not None:
                from .search import STRATEGIES
                from .study import replay_strategy
                if result["preview"]:
                    raise ValueError("比较策略时请使用原始实验约束。")
                result["strategy_replay"] = {s: replay_strategy(study, s, args.compare_strategies) for s in STRATEGIES}
            if args.verify_model is not None:
                result["artifact"] = verify_model(study, result, args.verify_model)
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            if args.require_confirmed and result["status"] != "confirmed":
                return 3
            if args.verify_model is not None and not result["artifact"]["passed"]:
                return 3
            return 0 if result["recommended"] or result["status"] == "preview" else 3
        if args.command == "dataset":
            paths = args.sources or choose_images()
            if not paths:
                raise ValueError("已取消选择图片。")
            manifest = create_dataset(paths, args.output, limit=args.limit, seed=args.seed,
                                      validation_count=args.validation_count, holdout_count=args.holdout_count,
                                      dedup=args.dedup)
            if args.holdout_count:
                print(f"留出集：{manifest.with_name('holdout.txt')}", file=sys.stderr)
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
            report = assess(args.recipe, args.validation, against=args.against, resize=args.resize,
                             class_labels=args.class_labels, original_model=args.original_onnx,
                             export_artifacts=args.export_artifacts)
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
                if "classification" in report:
                    stats = report["classification"]
                    print("Top-1 " + "  ".join(f"{k}={v:.2%}" for k, v in stats["top1"].items()), file=sys.stderr)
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
                suffix = f".{args.quant_mode}" if args.quant_mode in {"ptq", "hybrid", "auto-hybrid"} else ""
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
