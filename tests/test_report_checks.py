import json

import pytest

from rknn_bridge.cli import main
from rknn_bridge.report_checks import check_report


@pytest.fixture
def runs(tmp_path):
    def run(value, overlap):
        return {"samples": 3, "validation_rows_matching_calibration_content": overlap,
                "outputs": [{"name": "head=x", "rmse": value}, {"name": "aux", "rmse": 20.0}]}
    report = {"schema_version": 1, "candidate": run(0.25, 0), "baseline": run(0.5, 1)}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    return path


def test_limits_are_per_output_and_inclusive(runs):
    result = check_report(runs, ["head=x=0.25"], ["head=x=-0.25", "aux=0"])
    assert result["passed"] and len(result["checks"]) == 3
    assert not check_report(runs, disjoint=True)["passed"]


def test_exceeded_limit_returns_distinct_cli_status(runs, capsys):
    assert main(["check-report", str(runs), "--max-rmse", "head=x=0.1"]) == 3
    assert json.loads(capsys.readouterr().out)["checks"][0]["actual"] == 0.25
    assert main(["check-report", str(runs), "--max-rmse", "typo=1"]) == 1


@pytest.mark.parametrize("rules", [[], ["head=x=NaN"], ["head=x=inf"], ["head=x=-1"],
                                  ["aux=1", "aux=2"]])
def test_invalid_rules_fail(runs, rules):
    with pytest.raises(ValueError):
        check_report(runs, rules)


def test_baseline_required_only_for_delta(runs):
    data = json.loads(runs.read_text())
    del data["baseline"]
    runs.write_text(json.dumps(data))
    assert check_report(runs, ["aux=20"], disjoint=True)["passed"]
    with pytest.raises(ValueError, match="against"):
        check_report(runs, max_delta=["aux=1"])


def test_mismatched_baseline_cannot_pass_disjoint_check(runs):
    data = json.loads(runs.read_text())
    data["baseline"]["samples"] = 10
    data["baseline"]["validation_rows_matching_calibration_content"] = 0
    runs.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="样本数"):
        check_report(runs, disjoint=True)


def test_absolute_outlier_gate_is_inclusive_and_requires_measurements(runs):
    with pytest.raises(ValueError):
        check_report(runs, max_abs=["head=x=1"])
    data = json.loads(runs.read_text())
    data["candidate"]["outputs"][0]["max_abs"] = 2
    runs.write_text(json.dumps(data))
    assert main(["check-report", str(runs), "--max-abs", "head=x=2"]) == 0
    assert main(["check-report", str(runs), "--max-abs", "head=x=1.9"]) == 3
    assert main(["check-report", str(runs), "--max-abs", "head=x=-2"]) == 1


@pytest.mark.parametrize("rmse", [None, True, float("nan"), -1])
def test_malformed_output_is_not_accepted(runs, rmse):
    data = json.loads(runs.read_text())
    data["candidate"]["outputs"][0]["rmse"] = rmse
    runs.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="RMSE"):
        check_report(runs, ["head=x=1"])
