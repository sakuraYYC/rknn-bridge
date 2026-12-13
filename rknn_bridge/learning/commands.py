"""Local CLI for audited continual learning. No automatic deployment."""

import json
import sys
from pathlib import Path


def register(sub):
    group = sub.add_parser("learn", help="用已测量的量化实验持续训练本地 Qwen 输出层")
    group.add_argument("--store", type=Path, help="学习库目录，默认使用 Studio 的 learning 子目录")
    commands = group.add_subparsers(dest="operation", required=True)
    commands.add_parser("status", help="查看训练、独立复测、版本和就绪状态")
    commands.add_parser("demo", help="在本地重算随包提供的两轮对照，不需要大模型")
    commands.add_parser("doctor", help="核对底座 SHA-256、词表、特征提取与双词元概率")
    add = commands.add_parser("add", help="原子导入一批本机的 study.json，不自动训练")
    add.add_argument("files", type=Path, nargs="+")
    add.add_argument("--partition", choices=("train", "check", "auto"), required=True)
    seed = commands.add_parser("bootstrap", help="加入公开实验数据，第 2 批包含第 1 批")
    seed.add_argument("stage", choices=("1", "2", "digits"))
    train = commands.add_parser("train", help="训练候选，独立复测。未通过时退出码 3，不自动启用")
    train.add_argument(
        "--objective",
        choices=("auto", "binary"),
        default="auto",
        help="auto 在训练内选排序权重，binary 固定二分类以复现内置实验",
    )
    for op, title in (
        ("verify", "校验适配器 SHA-256，逐条重算验收结论"),
        ("activate", "启用或回滚到已通过验收的版本"),
    ):
        command = commands.add_parser(op, help=title)
        command.add_argument("version")
        if op == "verify":
            command.add_argument(
                "--native", action="store_true", help="重新加载权重，逐条原生推理，核对翻转与首次命中"
            )
        else:
            command.add_argument(
                "--protect-history",
                action="store_true",
                help="要求每个旧批次的首次命中数均不低于上一启用版",
            )
    commands.add_parser("disable", help="暂停使用适配器，保留所有学习记录")
    review = commands.add_parser("review", help="逐图复盘本轮首选组合相对各对照新增、失去的命中")
    review.add_argument("version", help="本机版本号或内置 case-1、case-2")
    scope = review.add_mutually_exclusive_group()
    scope.add_argument("--fresh", action="store_true", help="只对照本轮新增的独立图")
    scope.add_argument("--history", action="store_true", help="按历次新增复测批次比较旧能力与本轮变化")
    suggest = commands.add_parser("suggest", help="仅凭已有实验的 PTQ 和单组前缀给出下一组建议")
    suggest.add_argument("study", type=Path)


def progress(phase, i, n):
    if i == 0 or i == n or i % 25 == 0:
        print(f"{phase} {i}/{n}", file=sys.stderr, flush=True)


def run(args):
    from ..study import validate_study
    from . import benchmark, guide, runtime, samples
    from .store import HistoryRejected, Store, _read, home

    op = args.operation
    code = 0
    try:
        store = Store(args.store or home())
        if op == "demo":
            result = {
                "rounds": benchmark.history(),
                "benchmark_sha256": benchmark.DIGEST,
                "live": benchmark.prospective(),
            }
        elif op == "doctor":
            result = runtime.diagnose()
        elif op == "status":
            result = store.status()
        elif op == "add":
            result = {
                "added": store.add((args.partition, samples.observation(_read(f))) for f in args.files)
            }
        elif op == "bootstrap":
            stage = args.stage if args.stage == "digits" else int(args.stage)
            result = {"added": store.add(benchmark.additions(stage))}
        elif op == "review":
            scope = "history" if args.history else "fresh" if args.fresh else "overall"
            result = store.review(args.version, scope)
        elif op == "verify" and args.native:
            result = store.retest(args.version, progress=progress)
            if not result["reproduced"] or not result["evaluation"]["passed"]:
                code = 3
        elif op in ("verify", "train"):
            version = (
                store.train(progress=progress, objective=args.objective) if op == "train" else args.version
            )
            report = store.checked(version)
            result = {
                "version": version,
                "adapter_sha256": report["adapter_sha256"],
                "evaluation": report["evaluation"],
            }
            if not report["evaluation"]["passed"]:
                code = 3
        elif op in ("disable", "activate"):
            version = "" if op == "disable" else args.version
            try:
                store.switch(version, protect_history=op == "activate" and args.protect_history)
                result = {"active": version}
            except HistoryRejected as exc:
                code = 3
                result = {"active": store.read()["active"], "reason": str(exc)}
        elif op == "suggest":
            study = validate_study(_read(args.study))
            if study["target"] != samples.TARGET or study["sdk_version"] != samples.SDK_VERSION:
                raise ValueError("学习建议仅支持 RK3588 与 Toolkit2 2.5.0。")
            result = guide.suggest(store, guide.prefix(study))
            if result["status"] != "used":
                code = 3
        else:
            raise ValueError("未知的学习指令。")
    except (AttributeError, TypeError, IndexError, KeyError, StopIteration) as exc:
        raise ValueError("请检查学习记录、实验数据或 llama-server 的返回格式。") from exc
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return code
