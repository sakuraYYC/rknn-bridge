import http.client
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from rknn_bridge import lab_server


@pytest.fixture
def service():
    with lab_server.create_server(port=0, probe=sys.executable) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=2)


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        content = response.read()
        if response.getheader("Content-Type", "").startswith("application/json"):
            content = json.loads(content)
        return response.status, content
    finally:
        connection.close()


def test_loopback_page_and_health(service):
    assert service.server_address[0] == "127.0.0.1"
    status, page = request(service, "GET", "/")
    assert status == 200 and b"<title>" in page
    assert request(service, "GET", "/api/health") == (200, {"probe_available": True})
    assert request(service, "GET", "/missing")[0] == 404
    assert request(service, "GET", "/api/health", headers={"Host": "other.invalid"})[0] == 403
    assert request(service, "POST", "/api/ask", headers={"Origin": "https://other.invalid"})[0] == 403


def test_optional_probe(service, monkeypatch):
    monkeypatch.setattr(lab_server.shutil, "which", lambda name: None)
    with lab_server.create_server(port=0) as unconfigured:
        assert unconfigured.probe is None
    with pytest.raises(ValueError, match="找不到"):
        lab_server.create_server(port=0, probe="missing")
    service.probe = None
    assert request(service, "GET", "/api/health") == (200, {"probe_available": False})
    assert request(service, "POST", "/api/analyze", b"a", {"Content-Type": "audio/wav"})[0] == 503


def test_explicit_probe_can_resolve_relative_to_current_directory(monkeypatch):
    path = Path(sys.executable)
    monkeypatch.chdir(path.parent)
    monkeypatch.setenv("PATH", "")
    with lab_server.create_server(port=0, probe=Path(path.name)) as server:
        assert Path(server.probe).samefile(path)


def test_analyze_and_remove_audio(service, monkeypatch):
    outputs = {"duration_ms": 100, "sample_rate_hz": 8000, "rms_dbfs": -20, "peak_dbfs": 0,
               "clipped_fraction": 0.02, "active_frame_fraction": 0.8}
    files = []

    def run(args, **options):
        assert args[0] == service.probe
        assert options["timeout"] == lab_server.PROBE_TIMEOUT
        file = Path(args[1])
        assert file.read_bytes() == b"wave input"
        files.append(file)
        return subprocess.CompletedProcess(args, 0, json.dumps(outputs).encode(), b"")

    monkeypatch.setattr(lab_server.subprocess, "run", run)
    status, result = request(service, "POST", "/api/analyze", b"wave input", {"Content-Type": "audio/wav"})
    assert status == 200 and result["metrics"] == outputs
    assert any("削波" in text for text in result["findings"])
    assert any("重采样" in text for text in result["findings"])
    assert len(files) == 1 and not files[0].parent.exists()


@pytest.mark.parametrize(("outcome", "status"), [("invalid", 422), ("invalid-json", 502), ("timeout", 504)])
def test_bad_audio_or_probe_releases_slot_and_resources(service, outcome, status, monkeypatch):
    files = []

    def run(args, **kwargs):
        files.append(Path(args[1]))
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(args, lab_server.PROBE_TIMEOUT)
        return subprocess.CompletedProcess(args, int(outcome == "invalid"), b"invalid", b"invalid WAV")

    monkeypatch.setattr(lab_server.subprocess, "run", run)
    result, error = request(service, "POST", "/api/analyze", b"data", {"Content-Type": "audio/wav"})
    assert result == status and error["error"]
    assert not files[0].parent.exists()
    assert service.analysis_slots.acquire(blocking=False)
    service.analysis_slots.release()


def test_audio_is_rejected_before_reading_oversize_request(service):
    base_headers = {"Content-Type": "audio/wav"}
    assert request(service, "POST", "/api/analyze", b"", base_headers)[0] == 400
    assert request(service, "POST", "/api/analyze", b"x", {"Content-Type": "text/plain"})[0] == 415
    headers = {**base_headers, "Content-Length": str(lab_server.MAX_WAV_BYTES + 1)}
    assert request(service, "POST", "/api/analyze", b"", headers)[0] == 413
    assert request(service, "POST", "/api/analyze", b"", {**base_headers, "Content-Length": "-1"})[0] == 400


def test_questions_validate_and_forward_json(service, monkeypatch):
    helper = SimpleNamespace(answer=lambda question, model: {"answer": question, "sources": [], "model": model})
    monkeypatch.setitem(sys.modules, "rknn_bridge.lab_help", helper)
    header = {"Content-Type": "application/json"}
    for body in (b"bad", b"null", b'{"question": 0}', b'{"question": " "}', b'{"question": "\\udc00"}'):
        assert request(service, "POST", "/api/ask", body, header)[0] == 400
    body = json.dumps({"question": "  如何校准  "}).encode()
    service.model = "local-test"
    assert request(service, "POST", "/api/ask", body, header) == (
        200, {"answer": "如何校准", "sources": [], "model": "local-test"})


def test_slow_question_keeps_health_available_and_bounds_generation(service, monkeypatch):
    started = threading.Event()
    proceed = threading.Event()
    def answer(question, model=None):
        started.set()
        assert proceed.wait(timeout=4)
        return {"answer": question, "sources": []}

    monkeypatch.setitem(sys.modules, "rknn_bridge.lab_help", SimpleNamespace(answer=answer))
    args = (service, "POST", "/api/ask", b'{"question":"test"}', {"Content-Type": "application/json"})
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(request, *args)
        try:
            assert started.wait(timeout=4)
            assert request(service, "GET", "/api/health")[0] == 200
            assert request(*args)[0] == 429
        finally:
            proceed.set()
        assert first.result()[0] == 200
    assert request(*args)[0] == 200


@pytest.mark.parametrize(("rms", "fragment"), [(-120, "静音"), (-60, "停顿"), (-40, "通过")])
def test_findings_level_thresholds(rms, fragment):
    metrics = {"rms_dbfs": rms, "sample_rate_hz": 16000, "clipped_fraction": 0}
    assert fragment in lab_server._findings(metrics)[0]
