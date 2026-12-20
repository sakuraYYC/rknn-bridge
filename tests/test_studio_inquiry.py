"""Regression cases for model routing, validation scopes, and raw timing arithmetic."""

import pytest

from rknn_bridge.studio import inquiry, observations, showcase, timing_review


@pytest.fixture(scope="module")
def edge():
    _, data, _ = showcase.read()
    return data


def report(edge, question, limit=1, prior=None):
    return timing_review.report(
        edge["profile"], question, [limit], True, prior, edge["package"]["check"]["samples"]
    )


def test_local_models_respect_explicit_selection_and_cpu_only(monkeypatch):
    current = "rknn-bridge:expert-v2"
    lite = "rknn-bridge:expert3-lite"
    monkeypatch.delenv("RKNN_LAB_CPU_ONLY", raising=False)
    installed = [{"name": lite}]
    monkeypatch.setattr(inquiry.local_models, "installed", lambda: installed)
    assert not inquiry._model("", "auto")
    assert not inquiry._model(current, "facts")
    assert inquiry._model(current, "auto") == lite
    installed.append({"name": "qwen3:8b"})
    assert inquiry._model(current, "auto") == "qwen3:8b"
    assert inquiry._model(current, "selected") == current
    assert inquiry._model("another:local", "auto") == "another:local"
    monkeypatch.setenv("RKNN_LAB_CPU_ONLY", "1")
    assert inquiry._model(current, "auto") == current


@pytest.mark.parametrize(
    "message,correct",
    [
        ("RMSE 降低约 0.000949。", True),
        ("RMSE 降低 0.000949。", False),
        ("RMSE 降低约 0.000948。", False),
        ("体积大约 32000 字节。", False),
        ("样本 #39 是 T03。", False),
        ("样本 #3 是 T00。", False),
        ("T03 超时约 5.1%。", False),
        ("T03 的 #3 占 5.08%。", True),
    ],
)
def test_only_explicit_rounded_decimals_are_accepted(message, correct):
    evidence = "T03 样本 #3，体积 31492 字节，超时 39 次（5.08%），验证 RMSE 降低 0.0009491469。"
    assert inquiry._numbers_match(message, evidence) is correct


def test_separate_run_values_are_available_and_scoped(edge):
    q = "每轮 P95 是多少？和全局比呢？"
    view = {"budget_ms": 1, "prior_run": 3, "prior_ms": 1, "prior_slider": 1}
    assert observations.focus(q, view, ["speed"], True) == ["rounds"]
    title, lines, timing = report(edge, q, prior=3)
    assert timing["run"] is None and timing["compare_runs"]
    assert "全局 P95 为 1.005363 ms" in lines[0] and "第 3 轮 1.649064 ms" in title
    inquiry._timing_claims(title, timing)
    with pytest.raises(ValueError, match="逐项核对"):
        inquiry._timing_claims(title.replace("第 3 轮", "第 1 轮"), timing)
    with pytest.raises(ValueError, match="各轮"):
        inquiry._timing_claims("各轮 P95 均为 1.005363 ms。", timing)


def test_call_sample_and_active_round_selection(edge):
    _, _, timing = report(edge, "最严重的是哪一次？")
    assert timing["point"] == {"global_call": 539, "run": 3, "call": 27, "sample": 3, "ms": 2.407221}
    inquiry._timing_claims("第三轮 P95 为 1.649064 ms。合并 P95 为 1.005363 ms。", timing)
    for claim in (
        "全局 P95 为 1.649064 ms。",
        "P95 通过。",
        "还有 31/768 次超时。",
        "第一轮 P95 为 1.649064 ms。",
    ):
        with pytest.raises(ValueError):
            inquiry._timing_claims(claim, timing)
    title, _, last = report(edge, "那两次分别是哪次？", limit=2)
    assert "第 21 次" in title and last["late_calls"] == [533, 539]
    assert [p["sample"] for p in last["points"]] == [5, 3]
    _, _, last = report(edge, "那两次是哪两次？", limit=2, prior=3)
    assert last["run"] == 3 and last["calls"] == 256 and last["late_calls"] == [533, 539]


def test_no_timeout_is_different_from_p95_and_from_an_intervention(edge):
    assert "1.005363 ms" in report(edge, "P95 通过要求的最低预算是多少？")[0]
    assert "2.407221 ms" in report(edge, "要零超时最低预算是多少？")[0]
    _, _, trial = report(edge, "只修最慢一次，P95 能过吗？")
    assert trial["timeouts"] == [39] and trial["simulation"]["timeouts"] == 38
    with pytest.raises(ValueError, match="假设"):
        inquiry._timing_claims("P95 已通过，耗时 1 ms。", trial)
    inquiry._timing_claims("若只修最慢一次，试算后 P95 为 1 ms，已经通过。", trial)


def test_counterfactual_does_not_recycle_original_rate(edge):
    title, lines, trial = report(edge, "只修最慢一次，P95 能过吗？")
    assert any("38 次超时（4.95%）" in line for line in lines)
    proof = dict(operations=["speed"], answer=title + "".join(lines), timing=trial)
    assert inquiry._check("试算后 P95 为 1 ms，超时 38/768 次（4.95%）。", proof)
    inquiry._timing_claims("原始超时 39/768 次（5.08%），试算后仍有 38 次超时（4.95%）。", trial)
    for claim in (
        "假设只修一次，超时 38 次（5.08%）。",
        "试算后仍有 38 次超时，占 5.08%。",
        "试算后超时 39/768 次（5.08%）。",
        "试算后超时 38/256 次。",
        "试算后超时 39 次。",
        "试算后超时 38 次，超时率为 5.08%。",
        "原始超时率 4.95%，试算后超时率 5.08%。",
        "实测有 38 次超时，试算后仍有 38 次超时。",
    ):
        with pytest.raises(ValueError, match="超时"):
            inquiry._timing_claims(claim, trial)


def test_distinguish_board_sample_validation_from_full_release(edge):
    _, _, timing = report(edge, "实机通过了吗？")
    proof = dict(
        operations=["device", "speed"], answer="板端精度通过 8/8 份，P95 超出预算。", timing=timing
    )
    assert inquiry._check("板端 8 份样本全部通过。P95 超出预算。", proof)
    for claim in ("全部通过。", "整体通过。", "全部指标均通过。", "可直接交付。", "这是过热导致的。"):
        with pytest.raises(ValueError):
            inquiry._check(claim, proof)


def test_reject_unsupported_release_and_memory_claims(edge):
    _, _, timing = report(edge, "实机通过了吗？")
    proof = dict(operations=["device", "speed"], answer="板端精度通过 8/8 份，P95 超出预算。", timing=timing)
    for claim in ("设备确实能部署，时延试算满足要求。", "满足了部署条件。", "请按要求回答本轮问题。", "时延符合预算。"):
        with pytest.raises(ValueError):
            inquiry._check(claim, proof)
    assert inquiry._check("实机验证未通过，精度通过，但时延超预算。", proof)
    assert inquiry._check("目前不能部署。板端精度通过，P95 超出预算。", proof)
    for statement in ("比前一方案更省内存。", "模型文件小，显存占用更低。"):
        with pytest.raises(ValueError, match="文件大小"):
            inquiry._check(statement, {"operations":["decision"],"answer":"候选占用 200 字节。"})


def test_composite_diagnosis_requires_both_dimensions(monkeypatch, edge):
    _, _, timing = report(edge, "实机通过了吗？")
    proof = dict(operations=["device","speed"],answer="板端精度通过 8/8 份，P95 超出预算。",timing=timing)
    attempts = []

    def answer(model, system, data, field, options, log):
        text = "板端精度通过。" if not attempts else "板端 8 份留出样本的精度通过，但 P95 超出预算。"
        attempts.append(text)
        log.append({"step":field})
        return {"text":text,"cite":"device"}

    monkeypatch.setattr(inquiry, "_call", answer)
    log = []
    reply = inquiry._writer("local", "实机验证通过了吗？", [], proof, log)
    assert len(log) == 2 and log[0]["rejected"] and "超出预算" in reply["text"]
