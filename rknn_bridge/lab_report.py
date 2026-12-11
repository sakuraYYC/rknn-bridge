"""Project evaluate JSON into the small, path-free data model used by the lab."""

from .report_checks import _output_errors


MAX_OUTPUTS = 128
MAX_NAME_LENGTH = 256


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
    overlap = run.get("validation_rows_matching_calibration_content")
    if type(overlap) is not int or not 0 <= overlap <= samples:
        raise ValueError("报告需要有效的校准集与验证集重叠计数。")
    worst = {}
    for item in run["outputs"]:
        name = item["name"]
        if not name.strip() or not name.isprintable() or len(name) > MAX_NAME_LENGTH:
            raise ValueError(f"输出名须为可显示的非空文本，最长 {MAX_NAME_LENGTH} 个字符。")
        index = item.get("worst_sample")
        if type(index) is not int or not 1 <= index <= samples:
            raise ValueError("最大单样本 MAE 对应的样本编号超出范围。")
        worst[name] = index
    return errors, worst, overlap


def summarize_report(data):
    """Validate each run, realign by ONNX output name and recompute signed deltas."""
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("请导入 evaluate 生成的 schema_version=1 JSON 报告。")
    candidate = data.get("candidate")
    errors, worst, overlap = _run_metrics(candidate)
    prior, prior_worst, prior_overlap = {}, {}, None
    if "baseline" in data:
        baseline = data["baseline"]
        prior, prior_worst, prior_overlap = _run_metrics(baseline)
        if baseline["samples"] != candidate["samples"] or prior.keys() != errors.keys():
            raise ValueError("基线与当前方案的样本数或输出名称不一致。")

    outputs = []
    for name, rmse in errors.items():
        outputs.append({
            "name": name,
            "rmse": rmse,
            "baseline_rmse": prior.get(name),
            "rmse_delta": rmse - prior[name] if prior else None,
            "worst_sample": worst[name],
            "baseline_worst_sample": prior_worst.get(name),
        })
    return {
        "samples": candidate["samples"],
        "overlap_rows": overlap,
        "baseline_overlap_rows": prior_overlap,
        "outputs": outputs,
    }
