"""Loopback protocol and evaluation checks. No installed model or external network needed."""
import io
import json
import http.server
import threading
import time
from types import SimpleNamespace

import pytest

from rknn_bridge import lab_help
from rknn_bridge.studio import agent_eval, inquiry, serving

MODEL = "local/qwen-example"
ROOT = "/private/weights"


def event(delta, stop=None):
    return dict(id="request-a", model=MODEL, choices=[
        {"index": 0, "delta": delta, "finish_reason": stop}
    ])


def stream(text, usage=True):
    rows = [
        event({"role": "assistant", "reasoning_content": "private"}),
        event({"content": text[:3]}),
        event({"content": text[3:]}, "stop"),
    ]
    if usage:
        rows.append(dict(id="request-a", model=MODEL, choices=[], usage={
            "prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16,
        }))
    return rows


def encode(rows, done=True):
    return (b": heartbeat\n\n" + b"".join(
        b"data: " + json.dumps(item).encode() + b"\n\n" for item in rows
    ) + (b"data: [DONE]\n\n" if done else b""))


@pytest.fixture
def local_service(monkeypatch):
    row = dict(id=MODEL, root=ROOT, owned_by="vllm", max_model_len=4096)
    state = SimpleNamespace(models=[row], posts=[], reads=[], status=200, answer='{"tool":"timing"}')

    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self, data, mode="application/json"):
            self.send_response(state.status)
            self.send_header("Content-Type", mode)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

        def do_GET(self):
            state.reads.append(self.path)
            if self.path == "/version":
                self.send(b'{"version":"0.35.0"}')
            elif self.path == "/v1/models":
                self.send(json.dumps({"data":state.models}).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.posts.append((data, self.headers.get("Authorization")))
            self.send(encode(stream(state.answer)), "text/event-stream")

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as service:
        state.port = service.server_port
        monkeypatch.setenv("RKNN_BRIDGE_VLLM_PORT", str(state.port))
        thread = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            yield state
        finally:
            service.shutdown()
            thread.join(2)


def test_explicit_pairing_and_context(local_service, monkeypatch):
    server = SimpleNamespace(model="")
    monkeypatch.setenv("RKNN_BRIDGE_VLLM_KEY", "local-demo-value")
    assert serving.configure(server, {"action": "status"})["active"] is None
    assert not local_service.reads
    models = serving.configure(server, {"action": "list"})
    assert models["models"] == [dict(model=MODEL, context=4096, version="0.35.0")]
    assert not local_service.posts
    result = serving.configure(server, {"action": "connect", "model": MODEL})
    active = result["active"]
    assert result["probe"]["prompt_tokens"] == 12
    assert result["probe"]["first_text_ms"] is not None
    assert result["probe"]["completed"] and result["probe"]["requested"]
    body, auth = local_service.posts[0]
    assert auth == "Bearer local-demo-value" and body["stream_options"]["include_usage"]
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["tool"]
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert "workspace" not in json.dumps(body)
    connection = serving.resolve(server, "vllm", active["binding"])
    assert lab_help._diagnostic.get() is None
    with serving.turn(connection, MODEL) as stats, serving.measure("cite"):
        assert lab_help.chat(MODEL, "test", "private", schema={})["answer"] == local_service.answer
    assert lab_help._diagnostic.get() is None
    assert stats["calls"][0]["completion_tokens"] == 4
    trace = json.dumps([stats, result])
    assert not any(marker in trace for marker in ("local-demo-value", ROOT, "private", "Bearer"))
    other = serving.configure(server, {"action":"connect", "model":MODEL})["active"]
    assert other["binding"] != active["binding"]
    with pytest.raises(ValueError):
        serving.configure(server, {"action":"disconnect", "binding":active["binding"]})
    with pytest.raises(ValueError):
        serving.resolve(server, "vllm", active["binding"])
    with pytest.raises(ValueError):
        serving.resolve(server, "auto", other["binding"])
    assert server.vllm.binding == other["binding"]
    serving.configure(server, {"action":"disconnect", "binding":other["binding"]})
    assert server.vllm is None


def test_catalog_and_probe_are_strict(local_service):
    row = local_service.models[0]
    local_service.models.extend([dict(row, id="cloud:model"), dict(row, id="x", owned_by="other"),
                                 dict(row, id="not/an/id"), dict(row, id="empty", max_model_len=True)])
    assert list(serving._catalog(local_service.port)) == [MODEL]
    local_service.models.append(row)
    with pytest.raises(serving.Unavailable, match="重名"):
        serving._catalog(local_service.port)
    local_service.models = [row]
    server = SimpleNamespace()
    for text in ("broken", '{"tool":"size"}', '{"tool":"size","tool":"timing"}'):
        local_service.answer = text
        with pytest.raises(serving.Unavailable):
            serving.configure(server, {"action":"connect", "model":MODEL})
        assert not getattr(server, "vllm", None)


def test_binding_detects_replaced_model_before_sending_question(local_service):
    server = SimpleNamespace()
    serving.configure(server, {"action":"connect", "model":MODEL})
    local_service.models[0]["root"] = "/different"
    with pytest.raises(serving.Unavailable, match="重新连接"):
        with serving.turn(server.vllm, MODEL) as counters, serving.measure("cite"):
            lab_help.chat(MODEL, "test", "private", schema={})
    assert len(local_service.posts) == 1
    call = counters["calls"][0]
    assert not call["completed"] and not call["requested"]
    assert lab_help._diagnostic.get() is None


@pytest.mark.parametrize("code", [301, 400, 401, 403, 404, 429, 500])
def test_non_success_does_not_return_internal_message(code, local_service):
    local_service.status = code
    with pytest.raises(serving.Unavailable, match=str(code)) as failure:
        serving._catalog(local_service.port)
    assert "0.35.0" not in str(failure.value) and local_service.reads == ["/version"]


@pytest.mark.parametrize("port", ["1","08000","8000/","65536","8080@address","-1",""])
def test_port_only(monkeypatch, port):
    monkeypatch.setenv("RKNN_BRIDGE_VLLM_PORT", port)
    with pytest.raises(ValueError):
        serving._port()


@pytest.mark.parametrize("model", ["", "cloud", "cloud:8b", "-x", "/model", "a/b/x", "b:cloud", "bad\n", None])
def test_only_short_local_model_ids(model):
    with pytest.raises(ValueError):
        serving.configure(SimpleNamespace(), {"action":"connect", "model":model})


@pytest.mark.parametrize("kind", [
    "cut", "bad_stop", "id", "oversize", "foreign", "duplicate", "multi", "empty", "post_stop",
    "usage_before_stop", "trailing_usage", "think", "bad_index", "tool", "deadline", "malformed",
    "unicode", "non_text", "no_stop",
])
def test_malformed_or_partial_sse_is_rejected(kind):
    rows = stream("正常回答")
    sent = time.monotonic()
    if kind == "bad_stop":
        rows[2]["choices"][0]["finish_reason"] = "length"
    if kind == "id":
        rows[-1]["id"] = "another"
    if kind == "foreign":
        rows[1]["model"] = "another"
    if kind == "multi":
        rows[1]["choices"] *= 2
    if kind == "empty":
        rows = stream("")
    if kind == "post_stop":
        rows.insert(3, event({"content":"extra"}))
    if kind == "usage_before_stop":
        rows.insert(1, rows.pop())
    if kind == "trailing_usage":
        rows.append(rows[-1])
    if kind == "think":
        rows = stream("<think>hidden</think>")
    if kind == "bad_index":
        rows[1]["choices"][0]["index"] = False
    if kind == "tool":
        rows[1]["choices"][0]["delta"] = {"tool_calls": [{"name":"ignored"}]}
    if kind == "deadline":
        sent -= 95
    if kind == "unicode":
        rows = stream("\ud800")
    if kind == "non_text":
        rows[1]["choices"][0]["delta"]["content"] = {}
    if kind == "no_stop":
        rows = rows[:2]
    data = encode(rows, done=kind != "cut")
    if kind == "duplicate":
        data = data.replace(b'"index": 0', b'"index": 0,"index": 0')
    if kind == "oversize":
        data = b"x" * 65537
    if kind == "malformed":
        data = b"event: no\n"
    with pytest.raises((serving.Unavailable, ValueError)):
        serving.Measurement(None, "test")._read(io.BytesIO(data), sent, MODEL)


def test_stream_without_usage_is_unknown_not_zero():
    measurement = serving.Measurement(None, "cite")
    assert measurement._read(io.BytesIO(encode(stream("正常", False))), time.monotonic(), MODEL) == "正常"
    assert measurement.row["first_text_ms"] is not None
    assert measurement.row["prompt_tokens"] is None and measurement.row["completion_tokens"] is None


def test_recognize_actual_generation_vs_rules():
    server = SimpleNamespace(model="")
    catalog = agent_eval.catalog()
    assert len(catalog["cases"]) == 10
    for ix, task in enumerate(catalog["cases"]):
        result = agent_eval.evaluate(server, {"index": ix, **({"mode":"facts"} if ix == 0 else {"run":current})})
        row, current = result["row"], result["run"]
        assert task["id"] == row["id"] and row["verified"] and row["facts"] and row["routed"]
        assert not row["generated"] and row["anchor"] is None
    report = result["summary"]
    assert server.diagnostic_run is None
    assert (report["questions"],report["guard_passed"],report["verified"]) == (9,True,10)
    assert report["requests"] == report["generated"] == report["grounded"] == 0
    assert report["completion_tokens"] is None
    assert report["p50_ms"] <= report["p95_ms"]
    with pytest.raises(ValueError):
        agent_eval.evaluate(server, {"index":9, "run":current})


@pytest.mark.parametrize("invalid", [
    [],{},{"index":True}, {"index":1, "run":"none"}, {"index":-1}, {"index":0,"mode":"vllm"},
    {"index":0,"mode":"facts","topic":"else"}, {"index":0,"mode":"selected"},
    {"index":0, "mode":"auto"}, {"index":0, "mode":"facts", "binding":"unused"},
])
def test_prevent_unbound_or_out_of_order_runs(invalid):
    with pytest.raises(ValueError):
        agent_eval.evaluate(SimpleNamespace(model=""), invalid)


def test_followup_resets_when_binding_changes():
    server = SimpleNamespace(model="")
    state = agent_eval.evaluate(server, {"index":0,"mode":"facts"})
    with pytest.raises(ValueError):
        agent_eval.evaluate(server, {"index":2,"run":state["run"]})
    server.diagnostic_run.at -= inquiry.TTL + 1
    with pytest.raises(ValueError):
        agent_eval.evaluate(server, {"index":1,"run":state["run"]})


def test_missing_counters_do_not_inflate_success():
    assert agent_eval.match(1, "P95 为 1.005363 ms，未超 2 ms 预算，仍有 2/768 次超时。")
    assert not agent_eval.match(1, "P95 未通过，2/768 次超时。")
    assert not agent_eval.match(0, "板端验证全部通过。")
    assert not agent_eval.match(9, "anything")
    assert not agent_eval.match(1, None)


def test_example_cli_has_a_real_model_gate_and_never_overwrites(tmp_path):
    from examples import diagnostic_eval as cli

    path = tmp_path / "offline.json"
    assert cli.main(["--out", str(path), "--min-grounded", "1"]) == 3
    original = path.read_bytes()
    report = json.loads(original)
    assert cli.passes(report, 0)
    assert report["summary"]["requests"] == 0
    assert report["summary"]["grounded"] == 0
    assert report["complete"] and report["format"] == "rknn-bridge.diagnostics/1"
    assert all("binding" not in row and "run" not in row for row in report["rows"])
    with pytest.raises(SystemExit) as error:
        cli.main(["-o", str(path)])
    assert error.value.code == 2 and path.read_bytes() == original
    for key in ("verified", "facts", "routed"):
        report["summary"][key] -= 1
        assert not cli.passes(report, 0)
        report["summary"][key] += 1
