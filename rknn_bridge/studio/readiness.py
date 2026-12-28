"""Run the real input and split checks without launching an SDK or an inference."""

from .. import __version__
from ..json_input import canonical_digest, read_json
from .data import prepare
from .files import local, now, verify_file
from .health import diagnose
from .pipeline import conversion_plan
from .settings import checked

STEPS = {
    "config": "配方参数",
    "model": "原始模型",
    "data": "样本与划分",
    "plan": "转换计划",
    "runtime": "执行环境",
}


def quality(project, folder):
    """Use the cache's measured tensor ranges. Never use holdout values for tuning."""
    names = {s["sha256"]: s["id"] for s in project["samples"]}
    samples = read_json(local(folder, "samples.json"))
    by_part = {
        key: [r for r in samples["rows"] if r["part"] == key]
        for key in ("calibration", "validation")
    }
    report = {
        "duplicates": [
            {"id": names[r["source"]], "same_as": names[r["same_as"]]}
            for r in samples["duplicates"][:12]
        ],
        "validation_outside": None,
    }
    for key, rows in by_part.items():
        if not rows:
            continue
        constant = [names[r["source"]] for r in rows if r["min"] == r["max"]]
        report[key] = {
            "min": min(r["min"] for r in rows),
            "max": max(r["max"] for r in rows),
            "constant": len(constant),
            "examples": constant[:12],
        }
    if "calibration" in report and "validation" in report:
        c = report["calibration"]
        outside = [
            names[r["source"]]
            for r in by_part["validation"]
            if r["min"] < c["min"] or r["max"] > c["max"]
        ]
        report["validation_outside"] = {"count": len(outside), "examples": outside[:12]}
    return report


def _environment(config, action, family, probe):
    if action == "plan":
        return True, "生成配方可离线完成，无需 SDK。"
    if action == "baseline":
        from importlib.util import find_spec

        if find_spec("onnxruntime") is None:
            return False, "缺少 ONNX Runtime，无法执行 CPU 试跑。"
        return True, "已安装 ONNX Runtime，试跑不消耗编译预算。"
    env = probe()
    image = env["images"][family]
    if not image["ready"]:
        return False, image["detail"]
    if config["adapt"] and not env["onnxruntime"]:
        return False, "图适配需要 ONNX Runtime，请先补齐依赖。"
    return True, "已找到匹配的本机 SDK 镜像。"


def inspect_request(root, project, data, probe=None):
    action = data.get("action")
    report = {
        "schema_version": 1,
        "version": __version__,
        "created": now(),
        "project": project["id"],
        "revision": project["revision"],
        "action": action,
        "checks": [],
        "notes": [],
        "ready": False,
        "compilations": 0,
    }

    def add(key, ok, message):
        report["checks"].append(
            {"key": key, "label": STEPS[key], "ok": ok, "detail": message}
        )

    step = "config"
    try:
        config, ports = checked(project, action, data.get("config"))
        report.update(
            target=config["target"],
            mode=config["mode"],
            config_sha256=canonical_digest(config),
            budget=config["budget"]
            if action == "tune"
            else 0
            if action in ("plan", "baseline")
            else 1,
        )
        add(step, True, f"{config['target'].upper()} · {len(ports)} 个输入")
        step = "model"
        model = verify_file(local(root, "model.onnx"), project["model_sha256"])
        report["model_sha256"] = project["model_sha256"]
        add(step, True, "模型内容与导入时的 SHA-256 一致。")
        step = "data"
        folder, ds = prepare(root, project, config, ports, lambda *_: None)
        if ds:
            report["dataset"] = ds
            report["quality"] = quality(project, folder)
            counts = [
                ds["splits"][k]["count"]
                for k in ("calibration", "validation", "holdout")
            ]
            add(step, True, "校准 {} · 验证 {} · 留出 {}".format(*counts))
            if ds["duplicates"]:
                report["notes"].append(
                    f"已去除 {ds['duplicates']} 份预处理后相同的输入。"
                )
            if action == "evaluate" and not counts[2]:
                report["notes"].append("未分出留出集，本次只能获得验证集结果。")
            if action == "evaluate" and not (config["labels"] or config["rmse"]):
                report["notes"].append("未设置精度门限，本次只记录测量值。")
        else:
            add(step, True, "当前操作无需生成样本清单。")
        step = "plan"
        plan, _, _ = conversion_plan(model, folder, config)
        report.update(family=plan["family"], toolkit=plan["version"])
        report["notes"].extend(plan.get("notes", []))
        if plan.get("preflight"):
            types = sorted({r["type"] for r in plan["preflight"]})
            report["notes"].append(
                "需关注的算子 " + "、".join(types) + "。请核对图适配和板端结果。"
            )
        add(step, True, f"{plan['family']} {plan['version']}")
        step = "runtime"
        report["ready"], message = _environment(config, action, plan["family"], probe or diagnose)
        add(step, report["ready"], message)
    except (ValueError, FileNotFoundError) as exc:
        message = (
            "文件缺失，请检查工作区和项目记录。"
            if isinstance(exc, FileNotFoundError)
            else str(exc)
        )
        add(step, False, message[:512])
    return report
