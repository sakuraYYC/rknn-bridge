"""Recompute the paired public trials and exercise the same gates against a private temporary bank."""

import copy
import json
import math

import pytest
from test_learning import batch
from test_local_bases import _trained

from rknn_bridge import cli
from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.learning import benchmark, challenge, matrix, portable
from rknn_bridge.learning.store import HistoryRejected
from rknn_bridge.studio.files import atomic


def test_paired_public_probes_and_board_replay(tmp_path, capsys):
    result = matrix.bundled()
    assert len({r["id"] for r in result["rows"]}) == 6
    assert [r["guided"]["hits"] for r in result["rows"]] == [17, 15, 16, 13, 13, 13, 13]
    for row in result["rows"]:
        assert (row["models"], row["budget"], row["control"]["hits"]) == (28, 168, 5)
        assert row["gained"] - row["lost"] == row["guided"]["hits"] - row["control"]["hits"]
        assert row["better"] + row["equal"] + row["worse"] == 28
    one, two = result["rows"][0], result["rows"][-1]
    assert one["better"] == 21 and one["worse"] == 4 and two["parent"] == one["version"]
    assert two["upgrade"]["gained"] == 1 and two["upgrade"]["lost"] == 5
    extra = result["confirmation"]["rows"]
    assert [r["guided"]["hits"] for r in extra] == [14, 13]
    assert extra[1]["lost_seeds"] == [2106, 2107, 2110] and not result["upgrade_passed"]
    edge = result["board"]
    assert edge["seed"] == 1105 and edge["samples"] == 32 and edge["pair"] == [1, 2]
    assert edge["board"]["rmse"] == pytest.approx(0.0087222741)
    assert edge["timing"]["calls"] == 768 and edge["timing"]["p95_ms"] == pytest.approx(0.260746)
    assert edge["board"]["squared_error_peak"]["sample"] == 29
    assert cli.main(["learn", "--store", str(tmp_path / "never"), "benchmark"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "rows" not in data["rows"][0] and "rows" not in data["confirmation"]["rows"][0]
    assert result["sha256"] == data["sha256"] and result["rows"][0]["rows"]
    assert not (tmp_path / "never").exists()


def test_reject_tampered_board_and_shared_study():
    data = read_json(benchmark.CASE.with_name("paired.json"))
    result = matrix.bundled()
    runs = {r["version"]: r["rows"] for r in result["rows"]}
    board = data["board"]
    before = copy.deepcopy(board)
    board["values"][0][1][0] += 2
    with pytest.raises(ValueError, match="误差"):
        matrix._edge(board, runs)
    before["logs"][1] = before["logs"][0]
    with pytest.raises(ValueError, match="计时"):
        matrix._edge(before, runs)
    data["shared"][2]["seed"] = data["shared"][0]["seed"]
    with pytest.raises(ValueError, match="图编号"):
        matrix.verify(data)


def test_learning_tools_use_the_selected_graph_and_elapsed_seconds(monkeypatch):
    from rknn_bridge import lab_help
    from rknn_bridge.library import Library
    from rknn_bridge.record_tools import ask_record, check_record

    record = Library().get("learning")
    for question, op, word in [
        ("整批不超过 95 秒，哪个底座命中最多？", "learn_bases", "TinyLlama"),
        ("整批最多 80 秒，哪款底座能做到？", "learn_bases", "没有满足"),
        ("第二轮怎么样？", "learn_upgrade", "保留首轮"),
        ("图 1105 的首选分支？", "learn_graph", "1 + 2"),
        ("开发板上能跑多少 token？", "learn_board", "没有语言模型的板端 token 速度"),
    ]:
        result = ask_record(record, question, "")
        assert result["operation"] == op and word in result["answer"]
        assert check_record(record, result, question)["passed"]
        result["answer"] += "1"
        assert not check_record(record, result, question)["passed"]
    for question in ("图 9905", "图 2105 和图 2107", "整批最多 95 毫秒以内，哪个底座？"):
        with pytest.raises(ValueError, match="图|秒"):
            ask_record(record, question, "")
    monkeypatch.setattr(lab_help, "chat", lambda *args: pytest.fail("outside measurement domain"))
    for question in ("请给我写一首诗", "RK3566 上的板端时延？", "显存占用多少？"):
        assert ask_record(record, question, "local-test")["status"] == "insufficient_evidence"


def test_paired_policy_gates_both_metrics_and_rejects_reuse():
    a = matrix.bundled()["rows"][0]["rows"]
    b = copy.deepcopy(a)
    assert challenge.compare(a, b)["passed"]
    b[0]["guided"]["best_relative"] += 0.05
    decision = challenge.compare(a, b)
    assert not decision["passed"] and "误差" in decision["reasons"][0]
    b[1]["budget"] += 1
    with pytest.raises(ValueError, match="预算"):
        challenge.compare(a, b)
    assert not challenge.compare(a[:2], a[:2])["passed"]
    data = read_json(benchmark.CASE.with_name("recheck.json"))
    with pytest.raises(ValueError, match="重叠"):
        matrix.confirm(data, data)


@pytest.mark.parametrize("pass_gate", [False, True])
def test_recorded_does_not_disappear_on_restart_or_export(tmp_path, monkeypatch, pass_gate):
    reg, store, engine, v1 = _trained(tmp_path, True)
    store.add(batch(200))
    v2 = store.train(engine=engine)
    assert store.checked(v2)["evaluation"]["passed"]
    rows = matrix.bundled()["rows"]
    comparison = challenge.compare(rows[0]["rows"], rows[0 if pass_gate else -1]["rows"])
    proof = {
        "schema_version": 1,
        "kind": "rknn-bridge.paired-upgrade",
        "version": v2,
        "parent": v1,
        "prefix_sha256": "e" * 64,
        **comparison,
    }
    monkeypatch.setattr(challenge, "evaluate", lambda *args: proof)
    for _ in range(2):
        assert challenge.record(store, v2, None, None)["passed"] == pass_gate
    store = reg.store()
    status = store.status()["versions"][0]
    assert len(status["paired"]) == 1 and status["paired"][0]["passed"] == pass_gate
    assert reg.compare()["groups"][0]["rows"][0]["passed"] == pass_gate
    output = tmp_path / "certificate"
    if pass_gate:
        store.switch(v2)
        stamp = portable.export(store, output)
        assert portable.inspect(output) == stamp
        with pytest.raises(ValueError, match="父版本"):
            challenge.record(store, v2, None, None)
        store.switch(v1)
    else:
        with pytest.raises(HistoryRejected, match="实编"):
            store.switch(v2)
        assert store.current()[0] == v1
        with pytest.raises(HistoryRejected):
            portable.export(store, output, v2)
        assert not output.exists()
    digest = canonical_digest(proof)
    proof["rows"][0]["control"]["best_relative"] = math.inf
    with pytest.raises(ValueError):
        challenge._bound(proof, store.checked(v2))
    receipt = store.root / "runs" / v2 / ("paired-" + digest + ".json")
    atomic(receipt, {"passed": True})
    assert v2 in store.status()["unreadable"]
    with pytest.raises(ValueError, match="指纹"):
        store.switch(v2)
    assert store.current()[0] == v1
