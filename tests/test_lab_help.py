import json

import pytest

from rknn_bridge import lab_help


@pytest.mark.parametrize(("question", "title"), [
    ("麦克风削波后调低音量能恢复吗", "削波与峰值"),
    ("rms_dbfs 低如何排查静音", "静音、响度与活动帧"),
    ("采样率不同如何重采样", "采样率与输入格式"),
    ("voice-tensor 的输入布局是什么", "帧能量与模型输入布局"),
    ("怎么划分校准集与验证集", "量化校准集与独立验证集"),
    ("混合精度如何对比各层 RMSE", "混合精度与输出误差"),
    ("板端延迟 P95 如何统计", "板端延迟与模拟器"),
])
def test_retrieves_relevant_evidence(monkeypatch, question, title):
    monkeypatch.delenv("RKNN_LAB_OLLAMA_MODEL", raising=False)
    result = lab_help.answer(question)
    assert result["mode"] == "extractive" and result["sources"][0]["title"] == title
    assert result["answer"] == result["sources"][0]["excerpt"]


def test_no_matches_and_model_failure(monkeypatch):
    monkeypatch.setenv("RKNN_LAB_OLLAMA_MODEL", "local-test")
    def offline(*args):
        raise ConnectionRefusedError()
    monkeypatch.setattr(lab_help, "_generate", offline)
    assert not lab_help.answer("xyz987")["sources"]
    response = lab_help.answer("采样率")
    assert response["mode"] == "extractive" and response["sources"]
    assert "11434" in response["fallback_reason"] and "model" not in response


@pytest.mark.parametrize("complete", [True, False])
def test_local_chat_contract(monkeypatch, complete):
    monkeypatch.delenv("RKNN_LAB_OLLAMA_PORT", raising=False)
    monkeypatch.setenv("RKNN_LAB_OLLAMA_MODEL", "local-test")
    class LocalChat:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 11434)
        def request(self, method, path, body, headers):
            data = json.loads(body)
            self.path = path
            if path == "/api/show":
                assert data == {"model": "local-test"}
                return
            assert method == "POST" and path == "/api/chat" and data["stream"] is False
            assert data["model"] == "local-test" and "采样率" in data["messages"][1]["content"]
            assert "think" not in data
        def getresponse(self):
            return self
        def read(self, size):
            if self.path == "/api/show":
                return b'{"capabilities":["completion"]}'
            return json.dumps({"message": {"content": "测试回答"}, "done": complete,
                               "model": "local-test:latest"}).encode()
        def close(self):
            pass
        status = 200
    monkeypatch.setattr(lab_help.http.client, "HTTPConnection", LocalChat)
    result = lab_help.answer("采样率")
    if not complete:
        assert result["mode"] == "extractive" and "model" not in result
        return
    assert result["mode"] == "llm" and result["answer"] == "测试回答" and result["sources"]
    assert result["model"] == "local-test:latest" and result["elapsed_ms"] >= 0


def test_qwen3_uses_separate_local_server_and_preserves_json_budget(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setenv("RKNN_LAB_OLLAMA_PORT", "11435")
    factory = MagicMock()
    conn = factory.return_value
    response = conn.getresponse.return_value
    response.status = 200
    response.read.side_effect = [b'{"capabilities":["completion"]}',
                                 json.dumps({"model":"qwen3:8b","message":{"content":"{}"},"done":True}).encode()]
    monkeypatch.setattr(lab_help.http.client, "HTTPConnection", factory)
    result = lab_help.chat("qwen3:8b", "instructions", "input", {"type": "object"})
    assert factory.call_count == 2
    factory.assert_called_with("127.0.0.1", 11435, timeout=120)
    req = json.loads(conn.request.call_args.args[2])
    assert req["think"] is False and req["format"] == {"type": "object"}
    assert result["mode"] == "llm" and result["model"] == "qwen3:8b"


@pytest.mark.parametrize("extra", [
    {"remote_host": "https://example.org"}, {"remote_model": "other"},
    {"capabilities": ["embedding"]}, {"capabilities": "completion"}
])
def test_preflight_never_submits_prompt_to_remote_alias_or_non_chat_model(monkeypatch, extra):
    from unittest.mock import MagicMock
    factory = MagicMock()
    connection = factory.return_value
    reply = connection.getresponse.return_value
    reply.status = 200
    reply.read.return_value = json.dumps({"capabilities":["completion"], **extra}).encode()
    monkeypatch.setattr(lab_help.http.client, "HTTPConnection", factory)
    with pytest.raises(lab_help.ModelUnavailable):
        lab_help.chat("looks-local", "private material", "private question")
    connection.request.assert_called_once()
    method, path, body, _ = connection.request.call_args.args
    assert (method, path, json.loads(body)) == ("POST","/api/show",{"model":"looks-local"})


@pytest.mark.parametrize("value", ["0", "65536", "-1", "host:123", "", "3" * 5000])
def test_port_only_accepts_local_port_number(monkeypatch, value):
    monkeypatch.setenv("RKNN_LAB_OLLAMA_PORT", value)
    result = lab_help.answer("采样率", model="qwen3:8b")
    assert result["mode"] == "extractive" and "RKNN_LAB_OLLAMA_PORT" in result["fallback_reason"]
