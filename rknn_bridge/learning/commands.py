"""Local CLI for audited continual learning. No automatic deployment."""

import json
import sys
from pathlib import Path


def register(sub):
    group = sub.add_parser("learn", help="用实测量化结果训练本地 GGUF 或 Ollama 排序器")
    group.add_argument("--store", type=Path, help="学习库目录，默认使用 Studio 的 learning 子目录")
    group.add_argument("--base", help="本次命令使用的底座编号，不改变默认选择")
    commands = group.add_subparsers(dest="operation", required=True)
    commands.add_parser("models", help="列出已登记底座、数据分区和当前选择")
    commands.add_parser("compare", help="在相同训练和复测快照内比较各底座的最新版本，含未通过版本")
    attach = commands.add_parser("register", help="登记本地权重，不下载、不训练、不自动启用")
    source = attach.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf", type=Path, help="本机单文件 GGUF")
    source.add_argument("--ollama", help="本机 Ollama 的完整模型名，含标签")
    attach.add_argument(
        "--mode",
        choices=("auto", "lora", "head", "embed"),
        default="auto",
        help="auto 检查 GGUF 输出层。embed 只使用 Ollama 向量接口",
    )
    attach.add_argument("--name", help="GGUF 在工作台中的名称")
    commands.add_parser("use", help="选择后续使用的学习库，保留各底座的启用版本").add_argument("id")
    commands.add_parser("copy-data", help="只从其他底座复制实测记录，保留分区").add_argument("source")
    pack = commands.add_parser("export", help="导出已验收排序器及其历史数字摘要，不带底座、路径或缓存")
    pack.add_argument("--version", help="默认导出当前启用版")
    pack.add_argument("-o", "--output", type=Path, required=True)
    commands.add_parser("check-bundle", help="离线重算迁移包内的历史记录与验收结论").add_argument(
        "path", type=Path
    )
    deploy = commands.add_parser("deploy", help="使用本机底座复测迁移包，通过后生成独立、已启用的学习库")
    deploy.add_argument("path", type=Path)
    deploy.add_argument("-o", "--output", type=Path, required=True)
    paired = commands.add_parser("challenge", help="同图、同前缀、同预算复核两个版本的真实编译结果")
    paired.add_argument("version", help="候选编号，须有已验收的父版本")
    paired.add_argument("previous", type=Path, help="父版本的 learning_compare 实编目录")
    paired.add_argument("candidate", type=Path, help="候选的 learning_compare 实编目录")
    paired.add_argument("-o", "--output", type=Path)
    paired.add_argument(
        "--record", action="store_true", help="将本批永久绑定到候选，未通过则禁止启用和迁移"
    )
    commands.add_parser("status", help="查看训练、独立复测、版本和就绪状态")
    commands.add_parser("demo", help="在本地重算随包提供的两轮对照，不需要大模型")
    evidence = commands.add_parser("benchmark", help="离线重算六款底座的实编对照、独立复验和 RK3588 回放")
    evidence.add_argument("--details", action="store_true", help="附带逐图首选、命中和误差")
    commands.add_parser("doctor", help="核对模型指纹、特征维度和加载临时更新后的实际分数变化")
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
                "--paired",
                type=Path,
                nargs=2,
                metavar=("PREVIOUS", "CANDIDATE"),
                help="启用前再复核两版实编，首组命中和平均最佳相对误差均不得退步",
            )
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
    from . import benchmark, guide, portable, registry, runtime, samples
    from .store import HistoryRejected, _read, home

    op = args.operation
    code = 0
    try:
        independent = op in ("benchmark","demo","check-bundle")
        catalog = None if independent else registry.Registry(args.store or home())
        if getattr(args, "base", None) and op in ("register", "use", "models", "compare"):
            raise ValueError("全库操作不接受 --base。")
        store = None if independent else catalog.store(getattr(args, "base", None))
        if op == "register":
            if args.ollama is not None:
                from . import ollama

                if args.name is not None:
                    raise ValueError("Ollama 模型使用已安装的本机标签。")
                binding = ollama.binding(args.ollama, mode=args.mode)
            else:
                binding = registry.file_binding(args.gguf, args.name, args.mode)
            result = catalog.register(binding)
        elif op == "models":
            result = catalog.available()
        elif op == "compare":
            result = catalog.compare()
        elif op == "use":
            result = catalog.use(args.id).binding.public()
        elif op == "copy-data":
            result = catalog.copy_data(args.source, store.spec.key)
        elif op == "export":
            result = portable.export(store, args.output, args.version)
        elif op == "check-bundle":
            result = portable.inspect(args.path)
        elif op == "deploy":
            result = portable.deploy(args.path, store.binding, args.output, progress=progress)
        elif op == "challenge":
            from ..recipe import write_json_new
            from .challenge import evaluate, record

            result = (record if args.record else evaluate)(
                store, args.version, args.previous, args.candidate
            )
            if not result["passed"]:
                code = 3
            if args.output:
                write_json_new(args.output, result)
                result = {k: v for k, v in result.items() if k != "rows"}
        elif op == "benchmark":
            from . import matrix

            result = matrix.bundled() if args.details else matrix.summary()
        elif op == "demo":
            result = {
                "rounds": benchmark.history(),
                "benchmark_sha256": benchmark.DIGEST,
                "live": benchmark.prospective(),
            }
        elif op == "doctor":
            result = runtime.diagnose(binding=store.binding)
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
                store.switch(
                    version,
                    protect_history=op == "activate" and args.protect_history,
                    paired=getattr(args, "paired", None),
                )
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
