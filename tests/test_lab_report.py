import json

import pytest

from rknn_bridge.lab_report import MAX_NAME_LENGTH, MAX_OUTPUTS, summarize_report


def run(overlap=0):
    return {
        "recipe": "/private/path/to/recipe.json",
        "settings": {"hybrid_layers": ["private-note"]},
        "samples": 4,
        "validation_rows_matching_calibration_content": overlap,
        "outputs": [
            {"name": "luma/result", "rmse": 0.25, "worst_sample": 3, "worst_sample_inputs": ["private.wav"]},
            {"name": "边缘:0", "rmse": 0.0, "worst_sample": 1},
        ],
    }


def test_single_report_copies_only_requested_metrics():
    report = {"schema_version": 1, "validation_manifest": "/private/data.txt", "candidate": run(1)}
    summary = summarize_report(report)
    assert "private" not in json.dumps(summary)
    assert summary["samples"] == 4 and summary["overlap_rows"] == 1
    assert summary["baseline_overlap_rows"] is None
    assert summary["outputs"][0] == {
        "name": "luma/result", "rmse": 0.25, "baseline_rmse": None, "rmse_delta": None,
        "worst_sample": 3, "baseline_worst_sample": None,
    }


def test_reordered_outputs_use_measured_rmse_and_ignore_supplied_deltas():
    base = run(2)
    base["outputs"][0].update(rmse=0.5, worst_sample=4)
    base["outputs"].reverse()
    report = {"schema_version": 1, "candidate": run(), "baseline": base,
              "candidate_minus_baseline": [{"name": "luma/result", "rmse_delta": 999}]}
    result = summarize_report(report)
    assert result["baseline_overlap_rows"] == 2
    assert result["outputs"][0]["baseline_worst_sample"] == 4
    assert result["outputs"][0]["baseline_rmse"] == 0.5
    assert [output["rmse_delta"] for output in result["outputs"]] == [-0.25, 0.0]


@pytest.mark.parametrize("key,value", [
    ("name", "\ud800"), ("name", "a\nb"), ("name", " "), ("name", "边缘:0"),
    ("name", "a" * (MAX_NAME_LENGTH + 1)),
    ("worst_sample", True), ("worst_sample", 0), ("worst_sample", 5), ("worst_sample", None),
    ("rmse", True), ("rmse", -1), ("rmse", float("nan")), ("rmse", float("inf")),
])
def test_invalid_output_metrics_fail(key, value):
    candidate = run()
    candidate["outputs"][0][key] = value
    with pytest.raises(ValueError):
        summarize_report({"schema_version": 1, "candidate": candidate})


def test_invalid_baseline_overlap_is_rejected():
    with pytest.raises(ValueError, match="重叠"):
        summarize_report({"schema_version": 1, "candidate": run(), "baseline": run(5)})


@pytest.mark.parametrize("changes", [
    {"samples": 2**53}, {"outputs": []}, {"outputs": [None] * (MAX_OUTPUTS + 1)},
    {"validation_rows_matching_calibration_content": -1},
    {"validation_rows_matching_calibration_content": 5},
    {"validation_rows_matching_calibration_content": False},
])
def test_upload_limits_and_overlap(changes):
    with pytest.raises(ValueError):
        summarize_report({"schema_version": 1, "candidate": {**run(), **changes}})


def test_malformed_report_and_unmatched_sample_counts():
    renamed = run()
    renamed["outputs"][0]["name"] = "other"
    for report in (None, {}, {"schema_version": True, "candidate": run()},
                   {"schema_version": 1, "candidate": run(), "baseline": renamed},
                   {"schema_version": 1, "candidate": run(), "baseline": {**run(), "samples": 5}}):
        with pytest.raises(ValueError):
            summarize_report(report)
