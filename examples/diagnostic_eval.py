"""Reproduce the Studio diagnostic checks against its built-in RK3588 replay."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rknn_bridge.studio import agent_eval, serving


def run(ollama=None, vllm=None):
    server = SimpleNamespace(model=ollama or "")
    report = {"format": "rknn-bridge.diagnostics/1", **agent_eval.catalog(),
              "created_at": datetime.now(timezone.utc).isoformat(), "rows": []}
    options = {"mode": "selected" if ollama else "facts"}
    if vllm:
        reply = serving.configure(server, {"action": "connect", "model": vllm})
        options = {"mode": "vllm", "binding": reply["active"]["binding"]}
    try:
        for index in range(len(report["cases"])):
            result = agent_eval.evaluate(server, {"index": index, **options})
            report["rows"].append(result["row"])
            # Use the continuation handle only in this process, never in the report.
            options = {"run": result["run"]}
            report["summary"] = result["summary"]
    finally:
        if vllm:
            serving.configure(server, {"action": "disconnect", "binding": reply["active"]["binding"]})
    report["complete"] = len(report["rows"]) == len(report["cases"])
    return report


def passes(report, minimum):
    counts = report["summary"]
    return (report["complete"] and counts["guard_passed"] is True
            and counts["done"] == counts["routed"] == counts["facts"]
            == counts["verified"] == len(report["cases"])
            and counts["grounded"] >= minimum)


def main(argv=None):
    parser = argparse.ArgumentParser(description="使用工作台的内置实机回放评测。默认只复算，不调用模型。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ollama", metavar="NAME", help="已在本机安装的 Ollama 模型名")
    mode.add_argument("--vllm", metavar="ALIAS", help="本机 vLLM 提供的模型别名")
    parser.add_argument("-o", "--out", type=Path, help="写入新的 JSON 文件，默认输出到终端")
    count = sum(not item["guard"] for item in agent_eval.catalog()["cases"])
    parser.add_argument("--min-grounded", type=int, choices=range(count + 1),
                        help="至少多少道业务题需要模型作答、覆盖要点并通过证据复算")
    args = parser.parse_args(argv)
    if args.out and (args.out.exists() or args.out.is_symlink()):
        parser.error("输出文件已存在，请改用新文件名。")
    if args.ollama is not None and not args.ollama.strip() or args.vllm is not None and not args.vllm.strip():
        parser.error("模型名不能为空。")
    minimum = args.min_grounded
    if minimum is None:
        minimum = 1 if args.ollama or args.vllm else 0
    try:
        report = run(args.ollama, args.vllm)
        data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(data)
            print(json.dumps(report["summary"], ensure_ascii=False))
        else:
            sys.stdout.buffer.write(data.encode("utf-8"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if passes(report, minimum) else 3


if __name__ == "__main__":
    raise SystemExit(main())
