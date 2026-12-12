"""Project evaluate JSON into the small, path-free data model used by the lab."""

from .report_checks import _output_errors, overlap_count


MAX_OUTPUTS = 128
MAX_NAME_LENGTH = 256
MAX_RECALL_ROWS = 12


def _peak(item, samples):
    if "squared_error_peak" not in item:
        return {}
    peak = item["squared_error_peak"]
    if not isinstance(peak, dict):
        raise ValueError("请检查单样本平方误差占比。")
    sample, share = peak.get("sample"), peak.get("share")
    if (type(sample) is not int or not 1 <= sample <= samples or type(share) not in (float, int)
            or not 0 <= share <= 1):
        raise ValueError("请检查最大平方误差对应的样本编号和占比。")
    return {"squared_error_peak": {"sample": sample, "share": share}}


def _run_metrics(run):
    if isinstance(run, dict) and isinstance(run.get("outputs"), list) and len(run["outputs"]) > MAX_OUTPUTS:
        raise ValueError(f"诊断台最多支持 {MAX_OUTPUTS} 个输出。")
    try:
        errors = _output_errors(run)
    except ValueError as exc:
        # The CLI's detailed error can include an untrusted name from the upload.
        raise ValueError("请检查报告的样本数、输出名和 RMSE。") from exc
    samples = run["samples"]
    if samples > 2**53 - 1:
        raise ValueError("样本数超出网页可精确表示的整数范围。")
    overlap, basis = overlap_count(run)
    worst = {}
    for item in run["outputs"]:
        name = item["name"]
        if not name.strip() or not name.isprintable() or len(name) > MAX_NAME_LENGTH:
            raise ValueError(f"输出名须为可显示的非空文本，最长 {MAX_NAME_LENGTH} 个字符。")
        index = item.get("worst_sample")
        if type(index) is not int or not 1 <= index <= samples:
            raise ValueError("最大单样本 MAE 对应的样本编号超出范围。")
        worst[name] = index
    return errors, worst, overlap, basis


def summarize_report(data):
    """Validate each run, realign by ONNX output name and recompute signed deltas."""
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("请导入 evaluate 生成的 schema_version=1 JSON 报告。")
    candidate = data.get("candidate")
    errors, worst, overlap, basis = _run_metrics(candidate)
    prior, prior_worst, prior_overlap, prior_basis = {}, {}, None, None
    if "baseline" in data:
        baseline = data["baseline"]
        prior, prior_worst, prior_overlap, prior_basis = _run_metrics(baseline)
        if baseline["samples"] != candidate["samples"] or prior.keys() != errors.keys():
            raise ValueError("基线与当前方案的样本数或输出名称不一致。")

    outputs = []
    for (name, rmse), item in zip(errors.items(), candidate["outputs"], strict=True):
        outputs.append({
            "name": name,
            "rmse": rmse,
            "baseline_rmse": prior.get(name),
            "rmse_delta": rmse - prior[name] if prior else None,
            "worst_sample": worst[name],
            "baseline_worst_sample": prior_worst.get(name),
            **_peak(item, candidate["samples"]),
        })
    report = {
        "samples": candidate["samples"],
        "overlap_rows": overlap,
        "baseline_overlap_rows": prior_overlap,
        "overlap_basis": basis,
        "baseline_overlap_basis": prior_basis,
        "outputs": outputs,
    }
    if "drift" in data:
        from .drift import summarize_drift
        report["drift"] = summarize_drift(data)
    if "classification" in data:
        from .classification import summarize
        stats = summarize(data["classification"], report["samples"], "baseline" in data)
        if stats["output"] not in errors:
            raise ValueError("标注输出不在报告的输出名中。")
        if stats["classes"] > 2**53 - 1:
            raise ValueError("类别数超出网页可精确表示的整数范围。")
        rows = stats["per_class"]
        stats["observed_classes"] = len(rows)
        rows.sort(key=lambda r: (-r["vs_reference"]["recall_drop"],
                                 -r["vs_reference"]["regressed"], r["label"]))
        stats["per_class"] = rows[:MAX_RECALL_ROWS]
        # Keep all identities in evaluate JSON. The in-memory view is bounded.
        errors = stats["new_errors"]
        stats["new_errors"] = {"count": errors["count"], "pair_count": len(errors["pairs"]),
                               "pairs": [{**p, "count": len(p["samples"]), "samples": p["samples"][:32]}
                                         for p in errors["pairs"][:64]]}
        stats["gate"] = "rejected" if errors["count"] else "passed"
        for key in ("vs_reference", "vs_baseline"):
            if key in stats:
                # The web lab stores bounded summaries, never every prediction.
                paired = stats[key]
                stats[key] = {name: len(paired[name]) for name in ("changed", "regressed", "rescued")}
                stats[key]["first_regressions"] = paired["regressed"][:5]
        report["classification"] = stats
    return report
