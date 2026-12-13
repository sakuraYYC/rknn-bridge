import json
import math

import pytest

from rknn_bridge import llm_study
from rknn_bridge.json_input import read_json
from rknn_bridge.recipe import write_json_new


def test_template_cross_format_leakage_and_preserved_answer(tmp_path):
    from rknn_bridge.llm_preflight import prepare, render

    a = {"input": "Ａ b", "target": "a"}
    b = {"input": render("a  B", "deepseek-r1"), "target": "b"}
    c = {"input": render("a B", "smollm2"), "target": "c"}
    d = {"input": "only held", "target": "d"}
    _, test, stats = llm_study.datasets([a], [b, c, d])
    assert test == [d] and stats["holdout"]["removed"] == 2
    p = write_json_new(tmp_path / "train.json", [a])
    q = write_json_new(tmp_path / "check.json", [d])
    data = prepare(p, q, tmp_path / "portable", template="deepseek-r1")
    rows = read_json(data.parent / "holdout.json")
    assert rows[0]["target"] == "d" and rows[0]["input"].endswith("<｜Assistant｜><think>\n\n</think>\n\n")
    with pytest.raises(ValueError, match="模板"):
        render(rows[0]["input"], "chatml")


def test_shape_block_without_sdk_and_budget_is_not_extended(inputs):
    hf, cal, held, dest = inputs
    (hf / "config.json").write_text('{"model_type":"llama","hidden_size":576}', encoding="utf8")
    calls = []

    def track(*args):
        calls.append(args[2]["stage"])
        return worker(*args)

    with pytest.raises(ValueError, match="576"):
        llm_study.experiment(*inputs, worker=track)
    assert not calls and not dest.exists()
    path = llm_study.experiment(*inputs, worker=track, rates=[0.0, 0.5, 0.8], skip_unsupported=True)
    assert calls == ["reference", "build"]
    assert read_json(path)["requested_rates"] == [0.0]
    assert [d["status"] for d in read_json(dest / "preflight.json")["schedule"]] == [
        "planned",
        "blocked",
        "budget",
    ]


@pytest.mark.parametrize("stage", ["reference", "build"])
def test_failure_receipt_on_invalid_json_or_scores(inputs, stage):
    def malformed(hf, gguf, job, data, out):
        worker(hf, gguf, job, data, out)
        if stage == job["stage"]:
            (out / ("reference.json" if stage == "reference" else "scores.json")).write_text(
                "{}", encoding="utf8"
            )

    with pytest.raises(ValueError):
        llm_study.experiment(*inputs, worker=malformed)
    failure = read_json(inputs[-1] / "failure.json")
    assert failure["failed"] == ("reference" if stage == "reference" else "L00")
    assert failure["attempts"] == int(stage == "build") and not (inputs[-1] / "rkllm.json").exists()


@pytest.mark.parametrize("cfg", [{"hidden_size": 64}, {"vocab_size": 10}, {"model_type": "llama"}])
def test_mismatched_gguf_blocked_before_worker(inputs, cfg):
    from test_local_bases import fake_gguf

    hf, cal, held, dest = inputs
    (hf / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    g = fake_gguf(hf.parent / "wrong.gguf")
    with pytest.raises(ValueError, match="GGUF"):
        llm_study.experiment(g, cal, held, dest, reference=hf, worker=lambda *args: pytest.fail("launched"))
    assert not dest.exists()


def test_successful_exit_without_scores_is_never_accepted(inputs):
    def missing(hf, gguf, job, data, dest):
        if job.get("hybrid_rate") == 0.5:
            return
        worker(hf, gguf, job, data, dest)

    with pytest.raises(ValueError, match="L01.*scores.json"):
        llm_study.experiment(*inputs, worker=missing)
    root = inputs[-1]
    assert (root / "L00" / "scores.json").is_file()
    assert not (root / "rkllm.json").exists()
    status = read_json(root / "failure.json")
    assert status["failed"] == "L01" and status["completed"] == ["L00"] and not status["accepted"]


def test_text_package_gates_full_audit_and_driver(inputs):
    from rknn_bridge import cli, llm_package

    hf, cal, held, root = inputs
    report = llm_study.experiment(*inputs, worker=worker)
    target = root.parent / "package"

    def pack(t):
        return llm_package.ship(report, target, trial=t, model=hf, calibration=cal, holdout=held)

    with pytest.raises(ValueError, match="留出"):
        pack("L00")
    assert not target.exists()
    stamp = read_json(pack("L01"))
    assert stamp["trial"] == "L01" and stamp["status"] == "pc_accepted"
    assert not any(
        p.suffix == ".safetensors" or p.name in {"cal.json", "held.json"} for p in target.iterdir()
    )
    assert llm_package.verify(target)["driver_check"] == "not_checked"
    assert not llm_package.verify(target, driver="0.8.8")["passed"]
    assert llm_package.verify(target, driver="0.9.7")["passed"]
    assert cli.main(["check-rkllm-package", str(target), "--driver", "0.8.8"]) == 3
    with pytest.raises(ValueError, match="版本"):
        llm_package.verify(target, driver="0.9.x")
    with pytest.raises(FileExistsError):
        pack("L01")
    (target / "model.rkllm").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="二进制"):
        llm_package.verify(target)


@pytest.mark.parametrize("change", ["weight", "scores", "plan", "question", "artifact"])
def test_rkllm_ship_rejects_stale_evidence(inputs, change):
    from rknn_bridge import llm_package

    hf, cal, held, root = inputs
    report = llm_study.experiment(*inputs, worker=worker)
    target = root.parent / "package"
    path = {
        "weight": hf / "model.safetensors",
        "scores": root / "L01" / "scores.json",
        "plan": root / "plan.json",
        "question": held,
        "artifact": root / "L01" / "model.rkllm",
    }[change]
    path.write_bytes(b"[]")
    with pytest.raises(ValueError):
        llm_package.ship(report, target, trial="L01", model=hf, calibration=cal, holdout=held)
    assert not target.exists()


def test_deepseek_distill_alias_cannot_review_itself(monkeypatch):
    from rknn_bridge import lab_help, record_tools
    from rknn_bridge.library import Library

    data = Library().get("deepseek-r1")
    monkeypatch.setattr(lab_help, "chat", lambda *_: pytest.fail("model reviewed its own weights"))
    row = record_tools.ask_record(data, "这次 RKLLM 有哪些达标？", "deepseek-r1:1.5b")
    assert "87.82%" in row["answer"] and "92.92%" in row["answer"] and row["mode"] == "rules"


@pytest.mark.parametrize(
    "target,dtype,cores",
    [
        ("rk3588", "w4a16", 3),
        ("rk3588", "w8a8", 4),
        ("rk3576", "w8a8_g128", 1),
        ("rv1126b", "w8a8", 2),
        ("rk3562", "w4a16", 1),
        ("rk3566", "w8a8", 1),
        ("rk3588", "w8a8", True),
    ],
)
def test_reject_incompatible_sdk_recipe(target, dtype, cores):
    with pytest.raises(ValueError):
        llm_study.validate_job(target, dtype, cores, 0.5, 512)


@pytest.mark.parametrize("rate", [-0.1, 1, float("nan"), float("inf"), False])
def test_hybrid_bound(rate):
    with pytest.raises(ValueError):
        llm_study.validate_job("rk3588", "w8a8", 3, rate, 512)


def test_deduplicate_across_answers_and_unicode_input():
    a = {"input": "Ａ B", "target": "旧答案"}
    b = {"input": "a  b\n", "target": "替换答案"}
    c = {"input": "新问题", "target": "替换答案"}
    x, y, stats = llm_study.datasets([a, b], [a, b, c, c])
    assert x == [a] and y == [c]
    assert stats["calibration"]["removed"] == 1
    assert stats["holdout"]["removed"] == 3
    with pytest.raises(ValueError, match="独立"):
        llm_study.datasets([a], [b])


def test_weighted_perplexity_is_over_tokens_and_finite():
    rows = [
        {"tokens": 1, "matches": 0, "float_nll": 0, "quantized_nll": math.log(16)},
        {"tokens": 3, "matches": 3, "float_nll": 0, "quantized_nll": 0},
    ]
    result = llm_study.summarize(rows, 2, 0.75)
    assert result["perplexity"] == 2 and result["float_perplexity"] == 1 and result["passed"]
    assert llm_study.summarize(rows, 1.9, 0.76)["failures"] == ["max_perplexity", "min_token_agreement"]
    for value in (float("nan"), float("inf"), -1, 1e15):
        with pytest.raises(ValueError):
            llm_study.summarize([dict(rows[0], quantized_nll=value)], 2, 0.75)


@pytest.fixture
def inputs(tmp_path):
    hf = tmp_path / "tiny-model"
    hf.mkdir()
    write_json_new(hf / "config.json", {})
    (hf / "model.safetensors").write_bytes(b"fixture")
    cal = write_json_new(tmp_path / "cal.json", [{"input": "a", "target": "x"}])
    held = write_json_new(tmp_path / "held.json", [{"input": "b", "target": "y"}])
    return hf, cal, held, tmp_path / "export"


def worker(hf, gguf, job, data, destination):
    assert len(data["calibration"]) == 1
    if job["stage"] == "reference":
        assert gguf is None
        return write_json_new(destination / "reference.json", [{"nll": 0.0, "top": [2, 3]}])
    assert "holdout" not in data
    assert (gguf is not None) == (job["format"] == "gguf")
    (destination / "model.rkllm").write_bytes(str(job["hybrid_rate"]).encode())
    write_json_new(
        destination / "scores.json",
        [{"tokens": 2, "matches": 2 if job["hybrid_rate"] else 1, "float_nll": 0, "quantized_nll": 0.02}],
    )


def test_spend_only_authorized_budget_without_unearned_performance(inputs):
    path = llm_study.experiment(*inputs, rates=[0.0, 0.5, 0.75], worker=worker, budget=2)
    stored = llm_study.validate_record(read_json(path))
    assert stored["accepted"] == ["L01"] and stored["skipped"] == 1
    assert not (path.parent / "L02").exists()
    assert all(k not in path.read_text(encoding="utf-8") for k in ("tokens_per_second", "vmhwm_mb"))
    assert stored["trials"][1]["recipe"]["num_npu_core"] == 3
    preview = llm_study.replay_limits(path, max_ppl=20, min_agreement=0.5)
    assert all(v["passed"] for v in preview["trials"]) and preview["preview"]
    assert read_json(path)["accepted"] == ["L01"]
    stored["trials"][0]["passed"] = True
    with pytest.raises(ValueError, match="不一致"):
        llm_study.validate_record(stored)


def test_gguf_needs_corresponding_floating_reference(inputs):
    from test_local_bases import fake_gguf

    hf, cal, held, out = inputs
    gguf = hf.parent / "tiny.gguf"
    fake_gguf(gguf)
    with pytest.raises(ValueError, match="reference"):
        llm_study.experiment(gguf, cal, held, out, worker=worker)
    result = llm_study.experiment(gguf, cal, held, out, reference=hf, budget=1, worker=worker)
    report = read_json(result)
    assert not report["accepted"] and report["trials"][0]["recipe"]["format"] == "gguf"
    assert report["model_sha256"] != report["reference_sha256"]


def test_board_metrics_require_clean_log_matching_artifact(inputs):
    path = llm_study.experiment(*inputs, worker=worker)
    model = read_json(path)["trials"][1]["artifact_sha256"]
    log = path.parent / "runtime.log"
    trace = "I rkllm: rkllm-runtime version: 1.3.1, rknpu driver version: 0.9.8\nI rkllm: rkllm-toolkit version: 1.3.1\n"
    stats = dict(
        kind="rkllm_runtime",
        artifact_sha256=model,
        source="RKLLMPerfStat",
        generate_ms=2000.0,
        generate_tokens=12,
        vmhwm_mb=123,
    )
    file = write_json_new(path.parent / "runtime.json", stats)
    for content in (
        "",
        trace.replace("0.9.8", "0.8.8"),
        trace + "E rkllm: matmul run failed\n",
        trace + "W rkllm: driver version is too low",
    ):
        log.write_text(content)
        data = llm_study.board_stats(path, "L01", file, log)
        assert not data["valid"] and not {"tokens_per_second", "vmhwm_mb"}.intersection(data)
    log.write_text(trace)
    result = llm_study.board_stats(path, "L01", file, log)
    assert result["valid"] and result["tokens_per_second"] == 6 and result["vmhwm_mb"] == 123
    file.write_text(json.dumps(dict(stats, artifact_sha256="0" * 64)))
    with pytest.raises(ValueError, match="不匹配"):
        llm_study.board_stats(path, "L01", file, log)


def test_check_rkllm_binds_inputs_plan_and_actual_artifacts(inputs, tmp_path):
    from rknn_bridge.llm_audit import audit

    hf, cal, held, out = inputs
    path = llm_study.experiment(*inputs, worker=worker)
    args = dict(calibration=cal, holdout=held)
    plain = audit(path, **args)
    assert plain["passed"] and not plain["model_verified"] and not plain["artifacts_verified"]
    assert plain["trials"][0]["examined"] == 0
    live = audit(path, **args, model=hf, artifacts=out)
    assert live["model_verified"] and live["artifacts_verified"]
    previous = write_json_new(tmp_path / "previous.json", [{"input": " Ｂ ", "target": "different"}])
    with pytest.raises(ValueError, match="独立|重复"):
        audit(path, **args, previous_holdout=previous)
    with pytest.raises(ValueError, match="问答与编译计划"):
        audit(path, calibration=cal, holdout=previous)
    altered = dict(read_json(out / "plan.json"), budget=100)
    with pytest.raises(ValueError, match="计划"):
        audit(path, **args, plan=write_json_new(tmp_path / "changed.json", altered))
    (hf / "model.safetensors").write_bytes(b"different weights")
    with pytest.raises(ValueError, match="指纹"):
        audit(path, **args, model=hf)
    for name, data in (("model.rkllm", b"different model"), ("recipe.json", b"{}"), ("scores.json", b"[]")):
        entry = out / "L01" / name
        original = entry.read_bytes()
        entry.write_bytes(data)
        with pytest.raises(ValueError, match="不一致"):
            audit(path, **args, artifacts=out)
        entry.write_bytes(original)
    forged = read_json(path)
    forged["trials"][0]["passed"] = 0
    with pytest.raises(ValueError):
        llm_study.validate_record(forged)


def test_cli_audit_uses_original_gate_and_rejects_changed_output(inputs, capsys):
    from rknn_bridge.cli import main

    hf, cal, held, out = inputs
    path = llm_study.experiment(*inputs, worker=worker, budget=1)
    cmd = [
        "check-rkllm",
        str(path),
        "--calibration",
        str(cal),
        "--holdout",
        str(held),
        "--artifacts",
        str(out),
        "--model",
        str(hf),
    ]
    assert main(cmd) == 3
    assert json.loads(capsys.readouterr().out)["accepted"] == []
    (out / "L00/model.rkllm").write_bytes(b"wrong")
    assert main(cmd) == 1
    assert "产物指纹" in capsys.readouterr().err
