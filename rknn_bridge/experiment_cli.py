"""Command-line adapters for experiments and verified native artifacts."""

import json
from pathlib import Path

from .recipe import write_json_new


def register(sub):
    def command(name, help_text, *, output=True):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(experiment_command=True)
        if output:
            p.add_argument("-o", "--output", type=Path, required=True, help="写入新文件或目录")
        return p

    p = command("prepare-media", "按冻结的图像或 PCM16 合同批量生成张量和几何记录")
    p.add_argument("recipe", type=Path)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("sources", type=Path, nargs="+")
    p = command("prepare-input", "仅用已封装的前处理合同生成板端新输入，独立于留出集回放")
    p.add_argument("package", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p = command("adapt", "按固定规则改写 ONNX，浮点对照通过后导出 patch.json 和新配方")
    p.add_argument("source", type=Path)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--target", default="rk3588")
    p.add_argument("--resize", action="store_true")
    p = command("split", "按层前缀切图，逐候选以完整 ONNX 为基准复核 NPU → CPU 最终输出")
    p.add_argument("recipe", type=Path)
    p.add_argument("--prefix", required=True)
    p.add_argument("--reason")
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--holdout-labels", type=Path)
    p.add_argument("--max-new-errors", type=int)
    p.add_argument("--max-rmse", action="append", required=True)
    p.add_argument("--group", dest="groups", action="append", default=[])
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--max-bytes", type=int)
    p.add_argument("--max-fp16-groups", type=int)
    p.add_argument("--resize", action="store_true")
    p.add_argument("--preprocess", type=Path)
    p = command("ingest", "用已复核配方回灌独立现场数据，失败后在原验证集单独续搜", output=False)
    p.add_argument("root", type=Path, help="已验收实验目录")
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--labels", type=Path)
    p.add_argument("--threshold", type=float, default=3)
    p.add_argument("--resume-budget", dest="budget", type=int, default=2)
    p = command("board-probe", "按模拟器验证集的样本编号导出板端诊断输入")
    p.add_argument("recipe", type=Path)
    p.add_argument("--validation", dest="manifest", type=Path, required=True)
    p.add_argument("--report", type=Path)
    rows = p.add_mutually_exclusive_group(required=True)
    rows.add_argument("--sample", dest="samples", type=int, action="append")
    rows.add_argument("--all", dest="all_samples", action="store_true", help="按清单顺序导出全批样本")
    p.add_argument("--resize", action="store_true")
    p.add_argument("--fallback-layout", choices=("NCHW", "NHWC"))
    p = command("board-compare", "按编号并排比较浮点、模拟器和板端分类")
    p.add_argument("report", type=Path)
    p.add_argument("--probe", dest="plan", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--max-new-errors", type=int, help="候选相对浮点在实机新增错例上限，要求全量且产物已核对")
    p.add_argument("--top2-dir", type=Path, help="同次 evaluate --export-artifacts 导出的前两名分数目录")
    p.add_argument("--max-top1-ties", type=int, help="候选在板端出现并列最高分的样本数上限")
    p = command("readback", "将 bridge-audit 查询结果与冻结的编译端口逐项核对", output=False)
    p.add_argument("root", type=Path)
    p.add_argument("runtime", type=Path)
    p = command("audit-rknn", "核对独立 RKNN 二进制、板端端口与原配方，不能生成验收戳")
    p.add_argument("artifact", type=Path)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--resize", action="store_true")
    p = command("ship", "验证验收戳、回读和全部报告哈希后原子装配部署目录")
    p.add_argument("root", type=Path)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument("--sample", dest="samples", type=int, action="append")
    p.add_argument("--include-simulator", action="store_true",
                   help="显式附带 ONNX 权重和校准数据供离线 PC 重建，注意不要分发私有数据")
    p = command("replay-package", "重建冻结配方，在 PC 模拟器复测部署目录中的样本")
    p.add_argument("package", type=Path)
    p.add_argument("--recipe", type=Path, help="原实验 recommended.json，内含模拟器附件时可省略")
    p = command("check-package", "离线校验部署目录", output=False)
    p.add_argument("root", type=Path)
    p = command("board-check", "把部署包板端最终输出与完整 ONNX 逐样本对照")
    p.add_argument("package", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--experiment", type=Path, help="源实验目录，板端失败时同时禁止该实验再次装配")
    p = command("board-profile", "核对实机计时日志，按原始调用计算 P50、P95、P99 和超预算次数", output=False)
    p.add_argument("package", type=Path)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--max-p95-ms", type=float, help="单模型运行器 P95 上限，超过时退出码为 3")
    p.add_argument("-o", "--output", type=Path, help="写入新的 JSON 文件，默认打印")
    p = command("schedule", "按给定顺序安排 RK3588 多模型任务，计划和模型目录同级")
    p.add_argument("--entry", nargs=3, metavar=("PACKAGE", "MASK", "BUDGET_MS"), action="append", required=True)
    p.add_argument("--rounds", type=int, default=20)
    p = command("check-schedule", "从实测排队、推理和预算重新计算超时轮次")
    p.add_argument("path", type=Path)
    p.add_argument("result", type=Path)
    p = command("compare-schedules", "复算交替运行的同核与分核调度，验证逐组日志及计划指纹")
    p.add_argument("fleet", type=Path, help="包含 same.json、schedule.json 和已验收模型的目录")
    p.add_argument("--runs", type=Path, help="板端交替复测日志，默认为模型目录下的 pairs")
    from .llm_preflight import TEMPLATES

    p=command("rkllm-data","给原始问答套用固定对话模板，去重并冻结分区")
    p.add_argument("--template",choices=TEMPLATES,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--holdout",type=Path,required=True)
    for name,title in (("rkllm-inspect","离线检查本地模型结构和可用混合比例，不调用编译器"),
                       ("rkllm","独立 RKLLM 1.3.1 环境编译与留出文本逐 token 验收")):
        p=command(name,title,output=name=="rkllm")
        p.add_argument("model", type=Path, help="本机 HF 目录或 GGUF 模型")
        p.add_argument("--reference", type=Path, help="GGUF 对应的原始浮点 HF 目录")
        p.add_argument("--target", default="rk3588",type=str.lower)
        p.add_argument("--quantized-dtype", dest="dtype", default="w8a8",type=str.lower)
        p.add_argument("--num-npu-core", dest="cores", type=int, default=3)
        p.add_argument("--hybrid-rate", dest="rates", type=float, action="append")
        p.add_argument("--max-context", dest="context", type=int, default=512)
        p.add_argument("--budget", type=int, default=2)
        if name=="rkllm-inspect":
            p.add_argument("-o","--output",type=Path)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--skip-unsupported",action="store_true",help="只运行原预算内通过形状预检的比例，保存完整预检记录")
    for name in ("rkllm", "rkllm-preview"):
        if name == "rkllm-preview":
            p = command(name, "回放已有 RKLLM 分数，预览新门槛，不改变原结论")
            p.add_argument("path", type=Path)
        p.add_argument("--max-ppl", type=float, required=True)
        p.add_argument("--min-agreement", type=float, required=True)
    p=command("rkllm-ship","核对模型、配方、问答、二进制后装配一档通过 PC 验收的 RKLLM")
    p.add_argument("path",type=Path,help="已完成的 rkllm.json")
    p.add_argument("--trial",required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--reference",type=Path)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--holdout",type=Path,required=True)
    p=command("check-rkllm-package","复核 RKLLM 部署目录与可选的板端驱动版本",output=False)
    p.add_argument("package",type=Path)
    p.add_argument("--driver",help="从目标板 /sys/module/rknpu/version 读取的版本号")
    p.add_argument("-o","--output",type=Path)
    p = command("rkllm-board", "核对板端运行日志，出现驱动或计算错误时丢弃性能数字")
    p.add_argument("path", type=Path)
    p.add_argument("--trial", required=True)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p = command("check-rkllm", "核对编译计划、留出问答和可选产物，逐题检查验收敏感性", output=False)
    p.add_argument("path", type=Path, help="本轮 rkllm.json")
    p.add_argument("--plan", type=Path, help="默认为同目录的 plan.json")
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--previous-holdout", type=Path, help="核对本轮问答与上一批不重合")
    p.add_argument("--previous-report", type=Path, help="另给上一批 rkllm.json，对相同二进制做合并试算")
    p.add_argument("--artifacts", type=Path, help="含 L00 等候选目录的本轮实验根目录")
    p.add_argument("--model", type=Path, help="同时核对 HF 模型目录或 GGUF 文件")
    p.add_argument("--reference", type=Path, help="GGUF 对应的原始浮点 HF 目录")
    save = p.add_mutually_exclusive_group()
    save.add_argument("-o", "--output", type=Path, help="将复核摘要保存为新的 JSON")
    save.add_argument("--save-comparison", action="store_true",
                      help="另存含校准、两批问答原文与上轮分数的本地私有文件，供实验库复算")


def run(args):
    from . import board, deployment, field, graph_patch, llm_study, partition, preprocessing, scheduling
    from .json_input import read_json

    kwargs = vars(args).copy()
    command = kwargs.pop("command")
    kwargs.pop("experiment_command")
    output = kwargs.pop("output", None)
    passed = True
    if command == "schedule":
        items = kwargs.pop("entry")
        packages = [Path(d) for d, _, _ in items]
        masks = [int(s, 0) for _, s, _ in items]
        budgets = [float(b) for _, _, b in items]
        value = scheduling.schedule(packages, masks, budgets, output, **kwargs)
    elif command=="rkllm-inspect":
        from .llm_preflight import inspect
        kwargs["rates"]=kwargs["rates"] or [0.0,0.5]
        value=inspect(**kwargs)
        passed=value["passed"]
        if output:
            value=write_json_new(output,value)
    elif command=="rkllm-data":
        from .llm_preflight import prepare
        value=prepare(output=output,**kwargs)
    elif command=="rkllm-ship":
        from .llm_package import ship
        value=ship(output=output,**kwargs)
    elif command=="check-rkllm-package":
        from .llm_package import verify
        value=verify(**kwargs)
        passed=value["passed"]
        if output:
            value=write_json_new(output,value)
    elif command == "rkllm":
        kwargs["rates"] = kwargs["rates"] or [0.0, 0.5]
        value = llm_study.experiment(output=output, **kwargs)
        passed = bool(read_json(value)["accepted"])
    elif command == "check-rkllm":
        from .llm_audit import audit
        value = audit(**kwargs)
        passed = value["passed"]
        if output:
            value = write_json_new(output, value)
    elif command == "split":
        value = partition.split(output=output, **kwargs)["decision"]
        passed = value["status"] == "confirmed"
    elif command == "ingest":
        value = field.ingest(**kwargs)
        passed = read_json(value)["passed"]
    elif command == "readback":
        value = deployment.readback(**kwargs)
        passed = value["passed"]
    elif command == "check-package":
        value = deployment.verify_package(**kwargs)
    elif command == "board-check":
        value, passed = board.check_device(output=output, **kwargs)
    elif command == "board-profile":
        from .profiling import board_profile
        value = board_profile(**kwargs)
        passed = value.get("passed", True)
        if output:
            value = write_json_new(output, value)
    elif command in ("adapt", "board-probe", "ship", "prepare-media", "prepare-input"):
        if command == "ship" and not kwargs["samples"]:
            kwargs["samples"] = [1]
        func = {"adapt": graph_patch.adapt, "board-probe": board.probe, "ship": deployment.ship,
                "prepare-media": preprocessing.prepare_media, "prepare-input": preprocessing.prepare_input}[command]
        value = func(output=output, **kwargs)
    else:
        from .replay import audit_rknn, replay_package
        func = {"board-compare": board.compare_board,
                "audit-rknn": audit_rknn, "replay-package": replay_package,
                "check-schedule": scheduling.summarize_schedule, "compare-schedules": scheduling.compare_schedules,
                "rkllm-preview": llm_study.replay_limits,
                "rkllm-board": llm_study.board_stats}[command]
        result = func(**kwargs)
        passed = result.get("passed", True) and result.get("valid", True) and not result.get("timeouts")
        value = write_json_new(output, result)
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) if isinstance(value, dict) else value)
    return 0 if passed else 3
