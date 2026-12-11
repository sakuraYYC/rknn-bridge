"""Exercise the browser's context API without contacting Ollama or requiring C++."""

import http.client
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rknn_bridge import lab_help, lab_server


@pytest.fixture
def lab(monkeypatch):
    # Pin the mode so a developer's environment cannot trigger a real model call.
    monkeypatch.delenv("RKNN_LAB_OLLAMA_MODEL", raising=False)
    with lab_server.create_server(port=0, probe=sys.executable) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=2)


def api(lab, path, data=None, expected=200):
    headers = {}
    body = None
    if isinstance(data, bytes):
        headers["Content-Type"] = "audio/wav"
        body = data
    elif data is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(data).encode()
    connection = http.client.HTTPConnection(*lab.server_address, timeout=5)
    try:
        connection.request("GET" if body is None else "POST", "/api/" + path, body, headers)
        response = connection.getresponse()
        result = json.load(response)
        assert response.status == expected, result
        return result
    finally:
        connection.close()


@pytest.fixture
def recordings(lab, monkeypatch):
    def run(args, **kwargs):
        samples = Path(args[1]).read_bytes()
        old = samples == b"private raw recording 1"
        metrics = {
            "duration_ms": 1000, "sample_rate_hz": 16000,
            "rms_dbfs": -10 if old else -15, "peak_dbfs": 0 if old else -3,
            "clipped_fraction": 0.05 if old else 0, "active_frame_fraction": 0.7,
            "filename": "/private/location.wav",
        }
        return subprocess.CompletedProcess(args, 0, json.dumps(metrics).encode(), b"")

    monkeypatch.setattr(lab_server.subprocess, "run", run)
    old = api(lab, "analyze", b"private raw recording 1")
    new = api(lab, "analyze", b"private raw recording 2")
    return {"audio_id": new["audio_id"], "baseline_id": old["audio_id"]}


def configure_chat(lab, monkeypatch, *, detail=None, references=("A",), action="listen", control="自动增益"):
    lab.model = "offline-test"
    def respond(model, system, prompt, schema):
        reply = {"references": references, "action": action}
        if "control" in schema["required"] and detail is None:
            reply["control"] = control
        else:
            reply["diagnosis"] = detail or "请先对照最差样本复查。"
        return {"answer": json.dumps(reply), "mode": "llm", "model": model, "elapsed_ms": 10}
    chat = Mock(side_effect=respond)
    monkeypatch.setattr(lab_help, "chat", chat)
    return chat


def test_compare_review_and_follow_up(lab, recordings, monkeypatch):
    comparison = api(lab, "compare", recordings)
    assert comparison["comparable"] and comparison["clipped_delta_pp"] == -5
    assert comparison["rms_delta_db"] == -5
    chat = configure_chat(lab, monkeypatch)
    first = api(lab, "ask", {**recordings, "question": "这次降低增益有效吗？"})
    assert first["mode"] == "llm" and first["model"] == lab.model
    assert [e["id"] for e in first["evidence"]] == ["A", "E"]
    assert "满幅占比下降" in first["verified"] and "无法判断识别率" in first["verified"]
    assert first["control"] == "自动增益" and "自动增益" in first["answer"]
    follow = api(lab, "ask", {**recordings, "question": "怎样复核？", "previous_id": first["answer_id"]})
    assert follow["answer_id"] != first["answer_id"]
    prompt = json.loads(chat.call_args.args[2])
    assert prompt["上轮讨论"]["回答"] == first["answer"]
    assert prompt["上轮讨论"]["问题"] == "这次降低增益有效吗？"
    assert "满幅占比下降，RMS下降，活动帧比例持平" in " ".join(prompt["实测"].values())
    assert "private" not in str(chat.call_args_list)


def test_demo_selects_one_output_and_rejects_cross_context_history(lab):
    demo = api(lab, "report/demo")
    assert demo["samples"] == 4
    assert demo["outputs"][0]["rmse_delta"] == pytest.approx(-0.31168443)
    context = {"report_id": demo["report_id"], "question": "如何复测？", "output": "edges"}
    first = api(lab, "ask", context)
    assert first["mode"] == "rules" and "持平" in first["answer"]
    assert "edges" in first["evidence"][1]["label"]
    assert "luma/result" not in str(first["evidence"])
    follow = dict(context, previous_id=first["answer_id"])
    api(lab, "ask", dict(follow, output="luma/result"), 400)
    api(lab, "ask", dict(follow, report_id=api(lab, "report/demo")["report_id"]), 400)
    api(lab, "ask", dict(context, output="does-not-exist"), 400)
    api(lab, "ask", dict(context, output=["edges"]), 400)


def test_upload_hides_untrusted_names_and_original_paths_from_model(lab, monkeypatch):
    report = json.loads(lab_server.EXAMPLE.read_text(encoding="utf-8"))
    report["validation_manifest"] = "/private/manifest"
    output = "private instructions · head:0"
    for run in (report["candidate"], report["baseline"]):
        run["recipe"] = "/private/experiment.json"
        run["outputs"][0].update(name=output, worst_sample_inputs=["/private/person.wav"])
    summary = api(lab, "report", report)
    assert "/private/" not in str(summary)
    chat = configure_chat(lab, monkeypatch, action="sample", references=("B",))
    context = {"report_id": summary["report_id"], "output": output, "question": "从哪个样本开始？"}
    first = api(lab, "ask", context)
    assert first["mode"] == "llm"
    assert output in first["evidence"][0]["label"]
    api(lab, "ask", dict(context, previous_id=first["answer_id"]))
    assert "private" not in str(chat.call_args_list)
    assert "RMSE 下降" in chat.call_args.args[2]
    assert "0.0293048" in first["evidence"][0]["value"]
    assert "4.12074" not in chat.call_args.args[2]


def test_invalid_combinations_and_expiration(lab, recordings, monkeypatch):
    audio, baseline = recordings["audio_id"], recordings["baseline_id"]
    report = api(lab, "report/demo")["report_id"]
    api(lab, "compare", dict(recordings, baseline_id=audio), 400)
    api(lab, "compare", dict(recordings, baseline_id=report), 410)
    api(lab, "report", {"schema_version": 1, "candidate": {}}, 422)
    query = dict(recordings, question="录音有什么区别？")
    first = api(lab, "ask", query)
    assert first["mode"] == "rules" and "下降" in first["answer"]
    follow = dict(query, previous_id=first["answer_id"])
    api(lab, "ask", dict(follow, audio_id=baseline, baseline_id=audio), 400)
    api(lab, "ask", dict(follow, previous_id=report), 410)
    api(lab, "ask", dict(query, report_id=report), 400)
    api(lab, "ask", dict(query, output="edges"), 400)
    api(lab, "ask", dict(query, audio_id=True), 400)
    now = lab_server.time.monotonic()
    monkeypatch.setattr(lab_server, "time", SimpleNamespace(monotonic=lambda: now + 1801))
    api(lab, "ask", follow, 410)
    api(lab, "compare", recordings, 410)
    # A fresh report must not make a stale answer usable again.
    fresh = api(lab, "report/demo")
    api(lab, "ask", {"question": "继续", "report_id": fresh["report_id"],
                     "previous_id": first["answer_id"]}, 410)


@pytest.mark.parametrize("invalid", [
    {"detail": "识别率提高了 89.76%。"},
    {"detail": "需建立对照录音以判断识别率变化，但削波效果未知。"},
    {"references": ["Z"]},
    {"action": "record"},
    {"control": "无根据的变量"},
])
def test_unverifiable_model_answers_fall_back_to_rules(lab, recordings, monkeypatch, invalid):
    configure_chat(lab, monkeypatch, **invalid)
    result = api(lab, "ask", dict(recordings, question="对比上一段有什么变化？"))
    assert result["mode"] == "rules" and result["fallback_reason"]
    assert "下降" in result["answer"] and "89.76" not in result["answer"]
    assert "model" not in result and result["actions"] and result["evidence"]


def test_compare_prioritizes_a_new_experiment_on_explicit_followup(lab, recordings, monkeypatch):
    configure_chat(lab, monkeypatch, action="recognition")
    first = api(lab, "ask", dict(recordings, question="能判断识别率吗？"))
    assert first["mode"] == "llm" and "标注" in first["actions"][0]["title"]
    chat = configure_chat(lab, monkeypatch, action="quiet", control="背景噪声")
    follow = api(lab, "ask", dict(recordings, question="还有什么代价？", previous_id=first["answer_id"]))
    assert "recognition" not in chat.call_args.args[3]["properties"]["action"]["enum"]
    assert follow["mode"] == "llm" and "弱音" in follow["actions"][0]["title"]
    assert "噪声" in follow["answer"] and follow["verified"] == first["verified"]


def test_non_comparative_answer_cannot_supply_new_numbers(lab, recordings, monkeypatch):
    configure_chat(lab, monkeypatch, detail="预计识别率为 99%。", action="repeat")
    result = api(lab, "ask", {"question": "任务效果如何？", "audio_id": recordings["audio_id"]})
    assert "99%" not in result["answer"] and result["mode"] == "rules"
    assert "数值" in result["fallback_reason"]


def test_limit_uses_exact_values_and_separates_followups(lab):
    demo = api(lab, "report/demo")
    row = demo["outputs"][0]
    query = {"report_id": demo["report_id"], "question": "哪些输出相对基线改善了？"}
    full = api(lab, "ask", query)
    assert full["sources"][0]["title"] == "混合精度与输出误差"
    assert "下降" in full["answer"] and "持平" in full["answer"]
    api(lab, "ask", dict(query, max_rmse=0.05), 400)
    query["output"] = row["name"]
    current = api(lab, "ask", dict(query, max_rmse=row["rmse"]))
    assert "当前方案达标" in current["answer"] and "基线超限" in current["answer"]
    strict = dict(query, max_rmse=0.01)
    assert "当前方案超限" in api(lab, "ask", strict)["answer"]
    api(lab, "ask", dict(strict, previous_id=current["answer_id"]), 400)
    for bad in (None, -0.1, False, "0.01", float("nan"), float("inf"), 10**400):
        api(lab, "ask", dict(query, max_rmse=bad), 400)
    api(lab, "ask", {"question": "达标吗？", "max_rmse": 1}, 400)
    api(lab, "ask", dict(query, metrics={"rmse": 0}), 400)


def test_overlap_prioritizes_new_split_over_deployment(lab, monkeypatch):
    raw = json.loads(lab_server.EXAMPLE.read_text(encoding="utf-8"))
    raw["baseline"]["validation_rows_matching_calibration_content"] = 1
    report = api(lab, "report", raw)
    chat = configure_chat(lab, monkeypatch, action="board")
    result = api(lab, "ask", {"report_id": report["report_id"], "question": "可以上线吗？"})
    assert result["mode"] == "rules" and "重叠" in result["answer"]
    assert "重新划分" in result["actions"][0]["title"]
    assert chat.call_args.args[3]["properties"]["action"]["enum"] == ["split"]
    assert "校准" in json.loads(chat.call_args.args[2])["手册"]


def test_bound_records_and_report_size(lab):
    old = lab.records.put("audio", {})
    for _ in range(96):
        lab.records.put("audio", {})
    api(lab, "ask", {"audio_id": old, "question": "如何复测？"}, 410)
    assert len(lab.records.entries) == 96
    api(lab, "report", {"comment": "x" * (2 * 1024 * 1024)}, 413)
