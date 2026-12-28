"""Public CLI for the workspace and the same readiness checks as its web UI."""

import json
import os
from pathlib import Path


def register(sub):
    def command(name, help_text):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(studio_command=True)
        return p

    studio = command("studio", "打开本地模型转换、量化、验收和实验管理工作台")
    studio.add_argument(
        "--workspace",
        type=Path,
        default=os.environ.get("RKNN_STUDIO_WORKSPACE") or None,
        help="私有项目目录。默认位于当前用户的应用数据目录",
    )
    studio.add_argument("--port", type=int, default=8766, help="本机端口，0 表示自动分配")
    studio.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    studio.add_argument("--model", help="实验问答使用的本地 Ollama 模型")
    studio.add_argument("--probe", type=Path, help="可选的 C++ 音频探针")
    studio.add_argument(
        "--knowledge-dir", type=Path, default=os.environ.get("RKNN_LAB_KNOWLEDGE_DIR") or None
    )
    studio.add_argument("--library", type=Path, default=os.environ.get("RKNN_LAB_LIBRARY") or None)
    from . import maintenance

    maintenance.register(command("workspace", "检查、备份、校验和恢复本机工作区"))
    doctor = command("doctor", "检查本机依赖、Linux Docker 和已准备的工具包镜像")
    doctor.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")
    group = doctor.add_mutually_exclusive_group()
    group.add_argument("--require-sdk", metavar="CHIP", help="检查指定芯片的编译条件，缺失时返回 3")
    group.add_argument("--prepare", metavar="CHIP", help="显式准备指定芯片的镜像，初次构建需要联网")
    verify = command("verify-bundle", "离线核对复现包文件清单和 SHA-256，按需解压至新目录")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--sha256", help="从独立渠道获得的整个 ZIP 的 SHA-256")
    verify.add_argument("--extract", type=Path, help="通过校验后解压到此新目录，不执行或覆盖任何文件")


def run(args):
    if args.command == "workspace":
        from .maintenance import run as maintain

        return maintain(args)
    if args.command == "studio":
        from .http import serve

        if not 0 <= args.port <= 65535:
            raise ValueError("端口须在 0 到 65535 之间。")
        serve(args)
        return 0
    if args.command == "verify-bundle":
        from .bundle import verify_bundle

        print(
            json.dumps(
                verify_bundle(args.bundle, args.sha256, extract=args.extract),
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    from ..profiles import get_profile
    from .health import diagnose, format_diagnosis

    chip = args.require_sdk or args.prepare
    profile = get_profile(chip) if chip else None
    if args.prepare:
        from ..runner import ensure_image

        ensure_image({"family": profile.family, "image": profile.image})
    report = diagnose()
    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else format_diagnosis(report))
    return 3 if profile and not report["images"][profile.family]["ready"] else 0
