"""Portable, non-executable summaries. Only copy the fields intended for review."""

import json
from html import escape
from pathlib import Path

from ..json_input import canonical_digest
from .bundle import artifact_path
from .files import state
from .review import checked_records

STAGES = {
    "baselined": "CPU 浮点试跑完成",
    "planned": "配方已生成",
    "compiled": "已编译，未评估",
    "listed": "候选层已读取",
    "measured": "已测量，未设限",
    "validation_only": "仅验证集通过",
    "rejected": "未通过验收",
    "no_match": "未找到合规方案",
    "confirmed": "PC 独立复核通过",
}
DEVICE = {
    "missing": "暂无板端结果",
    "readback": "端口核对通过",
    "mismatch": "端口核对未通过",
    "assembled": "已装配，待板端复核",
    "sampled": "板端抽样通过",
    "verified": "板端全量复核通过",
    "blocked": "实测未通过，暂停导出",
}
NAMES = {
    "plan": "生成配方",
    "baseline": "CPU 浮点试跑",
    "layers": "查询候选层",
    "convert": "编译模型",
    "evaluate": "量化评估",
    "tune": "搜索与复核",
}


def _port(port):
    return {key: port.get(key) for key in ("name", "layout", "shape", "dtype")}


def _device(edge):
    if not edge or not edge["runtime"]:
        return {"status": "blocked" if edge and edge["blocked"] else "missing"}
    observed = edge["runtime"]
    runtime = observed["runtime"]
    data = {
        "status": "readback" if observed["passed"] else "mismatch",
        "matched": observed["passed"],
        "api": runtime["api"],
        "driver": runtime["driver"],
        "inputs": [_port(port) for port in runtime["inputs"]],
        "differences": [d["field"] for d in observed["differences"]],
    }
    if pkg := edge["package"]:
        data.update(status="assembled", stamp_sha256=pkg["stamp_sha256"])
        if check := pkg["check"]:
            data.update(
                status="verified" if check["full_holdout"] else "sampled",
                passed=check["passed"],
                samples=len(check["samples"]),
                total=edge["holdout"],
                reference_sha256=check["reference_sha256"],
                full_holdout=check["full_holdout"],
                runtime_sha256=check["runtime_sha256"],
                rmse={k: v["rmse"] for k, v in check["outputs"].items()},
            )
            if "runner_sha256" in check:
                data["runner_sha256"] = check["runner_sha256"]
            if check["classification"]:
                data.update(
                    new_errors=len(check["new_errors"]), disagreements=len(check["class_disagreements"])
                )
            if not check["passed"]:
                data["status"] = "blocked"
    if edge["blocked"]:
        data["status"] = "blocked"
    if "profile" in edge:
        data["profile"] = {k: v for k, v in edge["profile"].items() if k != "times_ms"}
    if "profile_issue" in edge:
        data["profile_issue"] = True
    return data


def summarize(task, result):
    cfg, study, edge = checked_records(task, result)
    plan = result["plan"]
    demo = state(task.parent.parent).get("demo")
    if demo is True:
        demo = "image"
    data = {
        "kind": "studio_summary",
        "schema_version": 1,
        "bridge": result["version"],
        "action": result["action"],
        "verdict": result["verdict"],
        "target": plan["target"],
        "family": plan["family"],
        "version": plan["version"],
        "initial_mode": plan["quant_mode"],
        "inputs": [_port(port) for port in plan["inputs"]],
        "example_model": demo if demo in ("image", "audio", "spatial", "learning") else None,
        "model_sha256": result["model_sha256"],
        "config_sha256": result["config_sha256"],
        "limits": {"rmse": cfg["rmse"]},
        "device": _device(edge),
    }
    if cfg["labels"] and result["action"] != "baseline":
        data["limits"]["max_new_errors"] = cfg["max_new_errors"]
    if report := result.get("baseline"):
        data["baseline"] = {
            k: report[k] for k in ("runtime", "provider", "samples", "outputs", "validation_sha256")
        }
        if cls := report["classification"]:
            data["baseline"]["correct"] = cls["correct"]
    if edge and edge.get("field"):
        data["field"] = [
            {
                **{
                    k: batch[k] for k in ("batch", "passed", "samples", "rmse", "sha256", "report_sha256")
                },
                "shifted": len(batch["shifted"]),
                "new_errors": (batch["new_errors"] or {}).get("count"),
                "extra_builds": batch.get("continuation", {}).get("used", 0),
            }
            for batch in edge["field"]
        ]
    if ds := result["dataset"]:
        data["data"] = {
            "seed": None if cfg.get("fixed") else cfg["seed"],
            "duplicates": ds["duplicates"],
            "total": ds["total"],
            "unused": ds["unused"],
            **{k: v["count"] for k, v in ds["splits"].items()},
        }
    files = {f["name"]: f for f in result["files"]}
    if "candidate.rknn" in files:
        artifact_path(task, result, "candidate.rknn")
        data["binary"] = {k: files["candidate.rknn"][k] for k in ("bytes", "sha256")}
    data["reports"] = {
        k: f["sha256"]
        for k, f in files.items()
        if k
        in (
            "study.json",
            "report.json",
            "checks.json",
            "validation.json",
            "holdout.json",
            "patch.json",
            "baseline.json",
        )
    }
    for name in ("validation", "holdout"):
        if part := result.get(name):
            metrics = {
                "samples": part["samples"],
                "rmse": part["rmse"],
                "tensor_sha256": part["tensor_sha256"],
            }
            if cls := part.get("classification"):
                metrics.update(
                    float_top1=cls["top1"]["reference"],
                    top1=cls["top1"]["candidate"],
                    new_errors=cls["new_errors"]["count"],
                )
            data[name] = metrics
    if study:
        if patch := result.get("patch"):
            proof = patch["proof"]
            data["patch"] = {
                "nodes": len(patch["nodes"]),
                "trigger": patch["trigger"],
                "model_sha256": patch["model_sha256"],
                "samples": proof["rows"],
                "max_abs_error": proof["max_abs_error"],
                "limit": proof["limit"],
            }
        decision = result["decision"]
        data["limits"].update(bytes=cfg["max_bytes"], fp16_groups=cfg["max_fp16"])
        data["search"] = {
            "strategy": cfg["strategy"],
            "budget": cfg["budget"],
            "attempts": result["attempts"],
            "recommended": decision["recommended"],
            "frontier": decision["frontier"],
            "trials": [
                {
                    "id": trial["id"],
                    "groups": len(trial["groups"]),
                    "bytes": trial.get("bytes"),
                    "rmse": trial.get("rmse"),
                    "feasible": trial["id"] in decision["feasible"],
                }
                for trial in study["trials"]
            ],
        }
        if "guidance" in study:
            from ..learning.guide import outcome

            advice = outcome(study)
            data["search"]["guidance"] = {
                k: v for k, v in advice.items() if k not in ("scores", "input_sha256")
            }
    return data


def _e(v):
    if isinstance(v, float):
        return f"{v:.7g}"
    return "—" if v is None else escape(str(v))


def _table(labels, rows):
    cols = "".join(f'<th scope="col">{_e(v)}</th>' for v in labels)
    body = "".join("<tr>" + "".join(f"<td>{_e(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{cols}</tr></thead><tbody>{body}</tbody></table></div>'


def _measurements(data):
    if record := data.get("baseline"):
        rows = [[v["name"], v["min"], v["max"], v["rms"], v["distinct"]] for v in record["outputs"]]
        caption = f"ONNX Runtime {_e(record['runtime'])} · CPU · {record['samples']} 份验证样本"
        if "correct" in record:
            caption += f" · 浮点 Top-1 正确 {record['correct']}/{record['samples']}"
        return (
            f"<section><h2>原始 ONNX 输出</h2><p>{caption}</p>"
            + _table(("输出", "最小值", "最大值", "均方根 RMS", "不同结果数"), rows)
            + "<p>只推理了验证集，未执行 RKNN 编译和留出复核。RMS 描述浮点输出幅度。</p></section>"
        )
    parts = [(k, data[k]) for k in ("validation", "holdout", "device") if "rmse" in data.get(k, {})]
    if not parts:
        return ""
    names = {
        "validation": "PC 验证",
        "holdout": "PC 留出",
        "device": "板端全量" if data["device"].get("full_holdout") else "板端抽样",
    }
    limits = data["limits"]
    rows = []
    for key, part in parts:
        for output, value in part["rmse"].items():
            limit = limits["rmse"].get(output)
            outcome = "未设限" if limit is None else ("超限" if value > limit else "达标")
            rows.append([names[key], part["samples"], output, value, limit, outcome])
    text = "<h2>逐输出误差</h2>" + _table(("阶段", "样本", "输出", "RMSE", "上限", "判定"), rows)
    text += "<p>以 ONNX Runtime 浮点输出为参照。仅全量板端复核与 PC 留出集覆盖相同样本。判定使用未舍入的数值。</p>"
    if "max_new_errors" in limits:
        rows = [
            [names[k], v.get("float_top1"), v.get("top1"), v["new_errors"], limits["max_new_errors"]]
            for k, v in parts
            if "new_errors" in v
        ]
        if rows:
            text += "<h2>分类复核</h2>" + _table(
                ("阶段", "浮点 Top-1", "候选 Top-1", "新增错例", "上限"), rows
            )
    return text


def _search(data):
    if not (s := data.get("search")):
        return ""
    items = []
    for t in s["trials"]:
        result = "编译失败" if t["rmse"] is None else ("初筛通过" if t["feasible"] else "超限")
        if t["id"] == s["recommended"]:
            result = "PC 推荐"
        metrics = " · ".join(f"{name} {_e(v)}" for name, v in (t["rmse"] or {}).items())
        items.append([t["id"], t["groups"], t["bytes"], metrics or "—", result])
    caps = data["limits"]
    recheck = s["attempts"] - len(s["trials"])
    scope = f"搜索 {len(s['trials'])} 次，独立复编 {recheck} 次，预算 {s['budget']} 次。"
    if caps["fp16_groups"] is not None:
        scope += f"高精度组数上限 {_e(caps['fp16_groups'])}。"
    if caps["bytes"] is not None:
        scope += f"模型不超过 {_e(caps['bytes'])} 字节。"
    if advice := s.get("guidance"):
        if advice["status"] == "fallback":
            scope += f"{_e(advice['message'])}，沿用原搜索顺序。"
        else:
            before, after = (" + ".join(str(i) for i in advice[key]) for key in ("default", "chosen"))
            scope += (f"Qwen 版本 {_e(advice['version'][:8])} 在 {_e(advice['trial'])} 排序。"
                      f"敏感度首选组号 {before}，实测组号 {after}。")
            if advice["gain"] is None:
                scope += "本次未得到双组误差。"
            else:
                scope += (f"相对 PTQ 和两个单组最优值的误差降幅 {advice['gain']:.2%}，"
                          f"{'命中' if advice['benefit'] else '未命中'} 20% 目标。")
    return f"<h2>混合精度搜索</h2><p>{scope}初筛使用验证集。</p>" + _table(
        ("方案", "高精度组", "字节", "验证 RMSE", "结果"), items
    )


def html(data):
    style = (Path(__file__).parent / "web" / "summary.css").read_text(encoding="utf-8")
    stage, board = data["verdict"], data["device"]
    issue = stage in ("rejected", "no_match") or board["status"] in ("blocked", "mismatch")
    tone = "warn" if issue else "ok" if stage == "confirmed" else "neutral"
    chip = _e(data["target"].upper())
    example = " · 内置示例模型" if data["example_model"] else ""
    sections = [
        f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{chip} · RKNN Bridge 实验摘要</title><style>{style}</style></head>
<body><main>
<header><strong>RKNN Bridge</strong><span>实验摘要 · v{_e(data["bridge"])}</span></header>
<h1>{chip} · {NAMES[data["action"]]}</h1>
<p>{_e(data["family"])} {_e(data["version"])} · 起始模式 {_e(data["initial_mode"])}{example}</p>
<div class="hero {tone}"><b>{STAGES[stage]}</b><b>{DEVICE[board["status"]]}</b></div>"""
    ]
    if ds := data.get("data"):
        sections += [
            "<h2>数据划分" + (" · 固定清单" if ds["seed"] is None else "") + "</h2>",
            _table(
                ("原始", "重复", "校准", "验证", "留出", "未使用", "种子"),
                [
                    [
                        ds[k]
                        for k in (
                            "total",
                            "duplicates",
                            "calibration",
                            "validation",
                            "holdout",
                            "unused",
                            "seed",
                        )
                    ]
                ],
            ),
        ]
    if patch := data.get("patch"):
        sections += [
            "<h2>图适配 · 浮点对照</h2>",
            _table(
                ("改写节点数", "验证输入数", "最大绝对误差", "上限"),
                [[patch[k] for k in ("nodes", "samples", "max_abs_error", "limit")]],
            ),
            "<p>使用 ONNX Runtime 比较原图与补丁图。后续搜索与 PC 验证、留出测量均以补丁图为浮点参照。</p>",
        ]
        if board.get("reference_sha256") == data["model_sha256"]:
            sections.append(
                "<p>板端复核使用原图作为浮点参照，衡量从原图到部署模型的端到端误差。两列 RMSE 不能直接相减来推算模拟器与实机差异。</p>"
            )
    sections += [_measurements(data), _search(data), "<section><h2>输入与设备</h2>"]
    ports = [["ONNX", v] for v in data["inputs"]] + [["设备", v] for v in board.get("inputs", [])]
    sections.append(
        _table(
            ("来源", "端口", "布局", "类型", "形状"),
            [[k, v["name"], v["layout"], v["dtype"], " × ".join(map(str, v["shape"]))] for k, v in ports],
        )
    )
    if "api" in board:
        sections.append(f"<p>Runtime {_e(board['api'])} · 驱动 {_e(board['driver'])}</p>")
        if board["differences"]:
            sections.append(
                "<p>存在差异的字段包括 " + "、".join(_e(k) for k in board["differences"]) + "。</p>"
            )
    if "samples" in board:
        sections.append(f"<p>板端覆盖 {board['samples']} / {board['total']} 个留出样本。</p>")
    sections.append("<p>编译、模拟器验证和设备端口匹配均不能替代实机数值复核。</p></section>")
    if "field" in data:
        rows = [
            [
                b["batch"],
                b["samples"],
                b["shifted"],
                " · ".join(f"{k} {_e(v)}" for k, v in b["rmse"].items()),
                b["new_errors"],
                b["extra_builds"],
                "通过" if b["passed"] else "拒绝",
            ]
            for b in data["field"]
        ]
        sections += [
            "<h2>现场回灌</h2>",
            _table(("批次", "新增", "分布偏移", "RMSE", "新增错例", "续搜", "结论"), rows),
            "<p>每批按冻结配方在模拟器复编一次。分布偏移只作排查线索。续搜只使用原验证集，不能撤销拒绝。</p>",
        ]
    if p := board.get("profile"):
        rows = [
            [i, t["calls"], t["p50_ms"], t["p95_ms"], t["p99_ms"], t["max_ms"]]
            for i, t in enumerate(p["runs"], 1)
        ]
        rows.append(["合并", p["calls"], p["p50_ms"], p["p95_ms"], p["p99_ms"], p["max_ms"]])
        sections += [
            "<section><h2>板端单模型时延 · 毫秒</h2>",
            f"<p>循环使用 {p['samples']} 份输入，每轮先预热 {p['warmup']} 次。合并分位数按全部单次测量排序计算。</p>",
            _table(("轮次", "计时次数", "P50", "P95", "P99", "最大值"), rows),
            "<p>从已准备的张量到输出。包含输入布局转换，不含文件加载、数据采集与前处理。不能据此推算应用帧率。</p></section>",
        ]
    else:
        sections.append("<p>暂无可核对的单模型计时记录。</p>")
    hashes = {"原始 ONNX": data["model_sha256"], "配置": data["config_sha256"], **data["reports"]}
    if patch:
        hashes["补丁 ONNX"] = patch["model_sha256"]
    for batch in data.get("field", []):
        hashes[batch["batch"] + " · 批次"] = batch["sha256"]
        hashes[batch["batch"] + " · 报告"] = batch["report_sha256"]
    if binary := data.get("binary"):
        hashes[f"RKNN · {binary['bytes']} 字节"] = binary["sha256"]
    for k, title in (
        ("stamp_sha256", "部署戳"),
        ("runtime_sha256", "实机重放记录"),
        ("runner_sha256", "运行器"),
    ):
        if k in board:
            hashes[title] = board[k]
    hashes["摘要内容"] = canonical_digest(data)
    sections += [
        "<h2>SHA-256</h2>",
        "<dl>",
        *(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in hashes.items()),
        "</dl><footer>仅描述导出时的任务和样本。指纹用于核对内容，不能证明来源或替代部署验收戳。</footer></main></body></html>",
    ]
    return "\n".join(sections)


def render(task, result, name):
    data = summarize(task, result)
    text = (
        html(data)
        if name == "summary.html"
        else json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
    )
    return text.encode("utf-8")
