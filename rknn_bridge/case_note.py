"""Export bounded experiment measurements as reusable, path-free Markdown notes."""

import re

from .json_input import canonical_digest
from .study import decide, validate_study


_VERDICTS = {
    "confirmed": "独立复核通过，已推荐",
    "rejected": "独立复核失败，没有推荐模型",
    "no_match": "验证集未找到达标方案，没有推荐模型",
    "validation_only": "仅在验证集通过，缺少独立复核",
}


def _name(value):
    # Do not put arbitrary Markdown, paths, node names or file data into a note.
    if not isinstance(value, str) or not re.fullmatch(r"[\w\u3400-\u9fff][\w\u3400-\u9fff -]{0,47}", value):
        raise ValueError("案例名须用 1～48 个汉字、字母、数字、空格、下划线或连字符。")
    return value.strip()


def report_note(summary, name=None):
    """Use only the server projection produced by lab_report.summarize_report."""
    digest = canonical_digest(summary)
    key = "case" + digest[:12]
    title = _name(name) if name is not None else key
    stats = summary.get("classification")
    text = f"{title} 共 {summary['samples']} 组样本，当前方案与校准集重叠 {summary['overlap_rows']} 组"
    text += "（比较输入张量）。" if summary["overlap_basis"] == "tensors" else "（仅比较文件字节）。"
    if stats:
        rates, diff = stats["top1"], stats["vs_reference"]
        text += (f"{title} 当前 Top-1 为 {rates['candidate']:.4%}，ONNX 为 {rates['reference']:.4%}，"
                 f"相对 ONNX 纠正 {diff['rescued']} 例，新增错误 {diff['regressed']} 例。")
        if "baseline" in rates:
            prior = stats["vs_baseline"]
            text += (f"{title} 基线 Top-1 为 {rates['baseline']:.4%}，当前相对基线纠正 {prior['rescued']} 例，"
                     f"新增错误 {prior['regressed']} 例。")
        text += f"按召回率降幅记录 {len(stats['per_class'])} / {stats['observed_classes']} 个有样本的类别。"
    sections = [f"# {title} · 量化评估报告\n\n{text}"]
    for index, row in enumerate(summary["outputs"], 1):
        alias = f"O{index:02d}"
        value = (f"{title} 的 {alias} 当前 RMSE 为 {row['rmse']}，"
                 f"最大单样本 MAE 出现在第 {row['worst_sample']} 组。")
        if row["baseline_rmse"] is not None:
            value += f"{title} 的 {alias} 基线 RMSE 为 {row['baseline_rmse']}。"
        if drift := summary.get("drift"):
            i = index - 1
            value += (f"{title} 的 {alias} 浮点漂移最大绝对误差为 {drift['float'][i]['max_abs']}，"
                      f"浮点 RMSE 为 {drift['float'][i]['rmse']}，量化 RMSE 为 {drift['quantization'][i]['rmse']}，"
                      f"端到端 RMSE 为 {drift['end_to_end'][i]['rmse']}。")
        peak = row.get("squared_error_peak")
        if peak and peak["share"]:
            value += f"{title} 的 {alias} 第 {peak['sample']} 组占当前平方误差总和的 {peak['share']:.4%}。"
        sections.append(f"## {title} · {alias} 输出误差\n\n{value}")
    if stats:
        for item in stats["per_class"]:
            label, support = item["label"], item["samples"]
            delta, correct = item["vs_reference"], item["correct"]
            value = (f"{title} 类别 {label} 共 {support} 例，召回率从 ONNX 的 "
                     f"{correct['reference']}/{support} 变为当前的 {correct['candidate']}/{support}，"
                     f"相对 ONNX 纠正 {delta['rescued']} 例，新增错误 {delta['regressed']} 例")
            first = delta["first_regression"]
            if first:
                value += f"，首个新错为第 {first['row']} 组，把 {label} 误判为 {first['predicted']}"
                for pair in stats.get("new_errors", {}).get("pairs", []):
                    if pair["float"] == label:
                        ids = "、".join(map(str, pair["samples"]))
                        value += f"。{label}→{pair['quantized']} 的样本编号为 {ids}"
                        if pair.get("count", 0) > len(pair["samples"]):
                            value += "（节选）"
            sections.append(f"## {title} · 类别 {label} 的召回率\n\n{value}。")
    sections.append(f"## {title} · 记录指纹\n\n报告摘要 SHA-256 为 {digest}。")
    return {"filename": key + ".case.md", "markdown": "\n\n".join(sections) + "\n"}


def _failures(result, pick):
    """Keep the measured violation and its consequence together in one sentence."""
    if result["status"] == "no_match":
        yield "验证集", result["violations"][pick]
    elif result["status"] == "rejected":
        for key, label in (("validation", "复核验证集"), ("holdout", "留出集")):
            yield label, result["recheck"][key]


def case_note(data, name=None):
    """Recompute from the original study. Never turn an exploratory preview into a case."""
    study = validate_study(data)
    result = decide(study)
    chip, version = study["target"], study["sdk_version"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", chip) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", version):
        raise ValueError("无法将该芯片或 SDK 版本写入案例。")
    digest = canonical_digest(study)
    key = "case" + digest[:12]
    title = _name(name) if name is not None else key
    trials = study["trials"]
    pick = result["selected"] or result["closest"]
    row = next(t for t in trials if t["id"] == pick)
    label = "验证入选" if result["selected"] else "验证最接近"
    splits, limits = study["splits"], study["limits"]
    confirmation = study["confirmation"]
    counts = f'{splits["calibration"]["rows"]} 组校准、{splits["validation"]["rows"]} 组验证'
    if "holdout" in splits:
        counts += f'、{splits["holdout"]["rows"]} 组留出'
    verdict = _VERDICTS[result["status"]]
    summary = (f"{title} 的{label}方案为 {pick}，{verdict}。"
               f"{chip}，Toolkit2 {version}，PC 模拟器对照 ONNX，{counts}。"
               f"共尝试 {len(trials)} 种方案，其中 {len(result['feasible'])} 种验证达标。"
               f"{pick} 请求 {len(row['groups'])} 组 FP16，验证阶段文件为 {row['bytes']} 字节。")
    if 0 < len(row["groups"]) <= 8:
        groups = "、".join(f"G{i + 1:02d}" for i in row["groups"])
        summary += f"{title} 的 {pick} 组合为 {groups}，按原记录中的候选组顺序编号。"
    if limits.get("fp16_groups") is not None:
        summary += f"FP16 上限为 {limits['fp16_groups']} 组。"
    if limits.get("bytes") is not None:
        summary += f"文件上限为 {limits['bytes']} 字节。"
    if confirmation:
        summary += f"复核文件为 {confirmation['bytes']} 字节。"
    sections = [f"# {title} · 混合精度量化验收\n\n{summary}"]
    aliases = {v: f"O{i:02d}" for i, v in enumerate(limits["rmse"], 1)}
    for split, problems in _failures(result, pick):
        for issue in problems:
            metric = ("相对 ONNX 的新增错误数" if issue["metric"] == "new_errors" else
                      aliases[issue["output"]] + " RMSE" if issue["metric"] == "rmse" else
                      "文件字节数" if issue["metric"] == "bytes" else "FP16 组数")
            sections.append(f"## {title} · {split}超限，没有推荐模型的原因\n\n"
                            f"{title} 没有推荐模型，因为 {pick} 的{split} {metric} 为 {issue['actual']}，"
                            f"超过上限 {issue['limit']}。")
    for number, (output, limit) in enumerate(limits["rmse"].items(), 1):
        alias = f"O{number:02d}"
        line = (f"{title} 的 {alias} 在约束清单中排第 {number}，RMSE 上限为 {limit}。"
                f"PTQ 验证 RMSE 为 {trials[0]['rmse'][output]}，{label}方案 {pick} 为 {row['rmse'][output]}。")
        if confirmation:
            for part, split in (("validation", "验证集"), ("holdout", "留出集")):
                actual = confirmation[part][output]
                status = "超限" if actual > limit else "达标"
                line += f"{title} 重新编译 {pick} 后，{alias} 的{split} RMSE 为 {actual}，上限为 {limit}，{status}。"
        sections.append(f"## {title} · {alias} 的量化误差与复核\n\n{line}")
    sections.append(f"## {title} · 记录指纹\n\n实验规范化字段 SHA-256 为 {digest}。"
                    "输出按原记录中 RMSE 约束的顺序编号，仅记录 PC 模拟器实验。")
    return {"filename": key + ".case.md", "markdown": "\n\n".join(sections) + "\n"}
