import json
import math
from importlib.resources import files

import pytest

from rknn_bridge.cli import main
from rknn_bridge.search import group_layers, improves, next_groups, rank, violations
from rknn_bridge.study import decide, replay_strategy, validate_study
from rknn_bridge.worker import resolve_layers


@pytest.fixture
def demo():
    return json.loads(files("rknn_bridge").joinpath("lab_study.json").read_bytes())


def row(i, groups, value, size=10):
    return {"id": f"T{i:02d}", "groups": groups, "rmse": {"a": value}, "bytes": size}


def test_group_by_first_varying_component_or_explicit_prefix():
    layers = ["/model/head/cls", "/model/head/box", "/model/other/single"]
    expected = [{"name": "/model/head/*", "layers": sorted(layers[:2])},
                {"name": layers[2], "layers": [layers[2]]}]
    assert group_layers(layers, [], resolve_layers) == expected
    assert group_layers(layers, [layers[2], "/model/head/*"], resolve_layers) == expected[::-1]
    assert group_layers([layers[0]], [], resolve_layers)[0]["layers"] == layers[:1]
    with pytest.raises(ValueError, match="重叠"):
        group_layers(layers, ["/model/head/*", layers[0]], resolve_layers)
    with pytest.raises(ValueError):
        group_layers([], [], resolve_layers)


def test_screen_then_expand_the_best_parent_without_repeating():
    limits = {"rmse": {"a": 0.1}}
    rows = [row(0, [], 1), row(1, [0], 0.7), row(2, [1], 0.2)]
    assert next_groups(3, rows, limits) == [2]
    rows.append(row(3, [2], 0.3))
    assert next_groups(3, rows, limits) == [1, 2]
    for i in range(4, 8):
        rows.append(row(i, next_groups(3, rows, limits), 0.4))
    assert next_groups(3, rows, limits) is None
    assert len(set(tuple(t["groups"]) for t in rows)) == 8


def test_sensitivity_prioritizes_change_even_when_the_single_branch_is_worse():
    rows = [row(0, [], 0.0636), row(1, [0], 0.0648), row(2, [1], 0.06361), row(3, [2], 0.0592)]
    limits = {"rmse": {"a": 0.02}}
    assert next_groups(3, rows, limits, "greedy") == [1, 2]
    assert next_groups(3, rows, limits, "sensitivity") == [0, 2]
    # Do not use a large change on an output that is already within bounds.
    for trial in rows:
        trial["rmse"]["b"] = 1000 if trial["id"] == "T02" else 1
    assert next_groups(3, rows, {"rmse": {"a": 0.02, "b": 2000}}) == [0, 2]
    with pytest.raises(ValueError):
        next_groups(3, rows, limits, "unsupported")


def test_all_measured_groups_can_be_replayed_without_holdout(tmp_path, capsys):
    from rknn_bridge.lab_sweep import sweep
    experiments = sweep()
    assert len(experiments) == 8
    assert len({row["comparison"]["test_sha256"] for row in experiments.values()}) == 1
    for key, item in experiments.items():
        complete = validate_study(item["space"])
        actual = validate_study(item["study"])
        assert decide(actual)["status"] == "confirmed"
        assert "holdout" not in complete["splits"]
        with pytest.raises(ValueError, match="全部组合"):
            replay_strategy(actual, "greedy", 5)
        assert replay_strategy(complete, "sensitivity", 5)["selected"]
        greedy = replay_strategy(complete, "greedy", 5)
        assert (greedy["selected"] is None) == (key in {"16", "128"})
        assert len(set(replay_strategy(complete, "greedy")["attempts"])) == 7
        assert replay_strategy(complete, "greedy", 4) == replay_strategy(complete, "sensitivity", 4)
        assert item["comparison"]["methods"]["tune"]["correct"] == item["classification"]["correct"]["candidate"]
    path = tmp_path / "space.json"
    path.write_text(json.dumps(experiments["16"]["space"]))
    command = ["review-study", str(path), "--compare-strategies"]
    assert main([*command, "5"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["strategy_replay"] == experiments["16"]["replay"]
    assert main([*command, "8"]) == 1
    assert main([*command, "3", "--max-bytes", "40000"]) == 1


def test_branch_failure_and_strict_zero_do_not_break_exploration():
    trials = [row(0, [], 0.2), {"id": "T01", "groups": [0], "error": "RuntimeError"}, row(2, [1], 1e-205)]
    limits = {"rmse": {"a": 0}}
    assert rank(trials, limits)["closest"] == "T02"
    assert next_groups(2, trials, limits) == [0, 1]
    assert next_groups(2, trials, dict(limits, fp16_groups=1)) is None
    assert rank(trials, {"rmse": {"a": 5e-324}})["selected"] is None
    assert rank(trials, {"rmse": {"a": 1e-205}})["selected"] == "T02"


def test_frontier_and_streaming_winner_obey_limits():
    rows = [row(0, [], 0.9, 7), row(1, [0], 0.4, 10), row(2, [1], 0.3, 10),
            row(3, [0, 1], 0.2, 9)]
    limits = {"rmse": {"a": 0.4}, "bytes": 10, "fp16_groups": 1}
    decision = rank(rows, limits)
    assert decision["frontier"] == ["T00", "T02", "T03"]
    assert decision["selected"] == "T02" and decision["feasible"] == ["T01", "T02"]
    assert violations(rows[3], limits)[0]["metric"] == "fp16_groups"
    assert not rank(rows, dict(limits, bytes=8))["selected"]
    best = None
    for t in rows:
        if improves(t, best, rows[0], limits):
            best = t
    assert best["id"] == decision["selected"]


def test_rebuild_rejection_never_reselects_or_certifies_a_preview(demo):
    demo["decision"] = {"recommended": "FORGED"}
    baseline = validate_study(demo)
    decision = decide(baseline)
    assert decision["status"] == "confirmed" and decision["recommended"] == "T03"
    preview = decide(baseline, dict(baseline["limits"], fp16_groups=1))
    assert preview["selected"] == "T02" and preview["status"] == "preview"
    assert preview["recommended"] is None and not preview["recheck"]
    for split in ("validation", "holdout"):
        baseline["confirmation"][split]["edges"] = 9
        rejected = decide(baseline)
        assert rejected["selected"] == "T03" and rejected["recommended"] is None
        assert rejected["status"] == "rejected" and rejected["recheck"][split][0]["actual"] == 9


@pytest.mark.parametrize("bad", [None, True, -1, math.nan, math.inf, "0.4", 10**400])
def test_invalid_metrics_are_rejected(demo, bad):
    demo["trials"][0]["rmse"]["edges"] = bad
    with pytest.raises(ValueError):
        validate_study(demo)


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(budget=4),
    lambda d: d["confirmation"].update(id="T00"),
    lambda d: d["trials"][0].update(groups=[0]),
    lambda d: d["trials"][1].update(groups=[2]),
    lambda d: d["trials"][1].update(groups=[1]),
    lambda d: d["trials"][1].update(bytes=0),
    lambda d: d["trials"][1].update(rmse={"other": 0}),
    lambda d: d["limits"].update(bytes=True),
    lambda d: d["limits"].update(rmse={}),
    lambda d: d["limits"].update(rmse={"unknown": 1.0}),
    lambda d: d["groups"][1].update(layers=d["groups"][0]["layers"]),
    lambda d: d["splits"]["holdout"].update(rows=False),
])
def test_study_rejects_inconsistent_measurements(demo, mutation):
    mutation(demo)
    with pytest.raises(ValueError):
        validate_study(demo)


def test_offline_review_exit_codes_and_no_file_writes(demo, tmp_path, capsys):
    path = tmp_path / "study.json"
    path.write_text(json.dumps(demo))
    command = ["review-study", str(path)]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["recommended"] == "T03"
    assert main(command + ["--max-fp16-groups", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == "T02"
    assert main(command + ["--max-rmse", "luma/result=0.01"]) == 3
    assert json.loads(capsys.readouterr().out)["selected"] is None
    assert main(command + ["--max-rmse", "missing=42"]) == 1
    assert list(tmp_path.iterdir()) == [path] and json.loads(path.read_bytes()) == demo
