"""Optional, explicitly paired, loopback vLLM for Studio's record-bound assistant.

No service auto-discovery, process management, proxy or redirect support. Model IDs
and service metadata are consistency checks, not attestation of a trusted machine.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import http.client
import json
import os
import re
import secrets
import time

from .. import lab_help
from ..json_input import canonical_digest, parse_json

_CURRENT = ContextVar("studio_inference", default=None)
_LIMIT = 1024 * 1024
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._:-]{0,95})?")
_CLOUD = re.compile(r"(^|[:./_-])cloud(?:$|[:./_-])", re.I)
Unavailable = lab_help.ModelUnavailable


def _port():
    value = os.environ.get("RKNN_BRIDGE_VLLM_PORT", "8000")
    if not re.fullmatch(r"[1-9][0-9]{0,4}", value) or not 1024 <= int(value) <= 65535:
        raise ValueError("RKNN_BRIDGE_VLLM_PORT 应为 1024 到 65535 之间的端口号。")
    return int(value)


def _headers():
    headers = {"Content-Type": "application/json", "Connection": "close"}
    key = os.environ.get("RKNN_BRIDGE_VLLM_KEY", "")
    if key:
        if not re.fullmatch(r"[!-~]{1,512}", key):
            raise Unavailable("请检查本机 vLLM 密钥格式。")
        headers["Authorization"] = "Bearer " + key
    return headers


def _model_id(name):
    return isinstance(name, str) and _MODEL.fullmatch(name) and not _CLOUD.search(name)


@contextmanager
def _response(port, path, *, body=None, mark=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60 if body else 4)
    try:
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode() if body else None
        headers = _headers()
        if mark:
            mark()
        conn.request("POST" if body else "GET", path, data, headers)
        response = conn.getresponse()
        if response.status != 200:
            reason = {
                400: "请检查对话模板、结构化输出支持和上下文长度。",
                401: "请检查 RKNN_BRIDGE_VLLM_KEY。",
                403: "请检查本机服务权限。",
                404: "请检查服务类型和模型别名。",
                429: "服务繁忙，请稍后重试。",
            }.get(response.status, "请检查本机服务。")
            raise Unavailable(f"vLLM 返回 HTTP {response.status}。{reason}")
        yield response
    except TimeoutError as exc:
        raise Unavailable("等待本机 vLLM 超时。") from exc
    except (http.client.HTTPException, OSError) as exc:
        raise Unavailable(f"无法连接本机 vLLM，请检查 127.0.0.1:{port}。") from exc
    except (ValueError, KeyError, IndexError, TypeError, RecursionError) as exc:
        raise Unavailable("本机 vLLM 响应格式不正确。") from exc
    finally:
        conn.close()


def _get(port, path):
    with _response(port, path) as response:
        raw = response.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            raise Unavailable("vLLM 服务信息过长。")
        value = parse_json(raw)
        if not isinstance(value, dict):
            raise Unavailable("没有读到有效的 vLLM 服务信息。")
        return value


def _catalog(port):
    version = _get(port, "/version").get("version")
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+[\w.+-]{0,60}", version):
        raise Unavailable("无法识别本机 vLLM 版本。")
    rows = _get(port, "/v1/models").get("data")
    if not isinstance(rows, list) or len(rows) > 128:
        raise Unavailable("vLLM 模型列表不完整或过长。")
    catalog = {}
    for item in rows:
        if not isinstance(item, dict) or item.get("owned_by") != "vllm" or not _model_id(item.get("id")):
            continue
        name = item["id"]
        if name in catalog:
            raise Unavailable("服务提供了重名模型，请设置唯一的模型别名。")
        length = item.get("max_model_len")
        root = item.get("root")
        if not isinstance(root, str) or not root or type(length) is not int or length <= 0:
            continue
        catalog[name] = {
            "model": name, "context": length, "version": version,
            "identity": canonical_digest([name, version, length, root]),
        }
    if not catalog:
        raise Unavailable("没有可用的 vLLM 文本模型。请用 --served-model-name 设置简短别名。")
    return catalog


@dataclass(frozen=True)
class Connection:
    port: int
    model: str
    identity: str
    version: str
    context: int
    binding: str

    def check(self, model):
        if self.model != model or self.port != _port():
            raise Unavailable("本机服务设置已更改，请重新连接 vLLM。")
        row = _catalog(self.port).get(model)
        if not row or row["identity"] != self.identity:
            raise Unavailable("vLLM 模型或服务信息已变化，请重新连接。")

    def public(self):
        return dict(model=self.model, context=self.context, version=self.version,
                    binding=self.binding, port=self.port)


def configure(server, data):
    """Explicit operator actions. No record or conversation is sent during pairing."""
    if not isinstance(data, dict):
        raise ValueError("请提交本机服务设置。")
    action = data.get("action")
    active = getattr(server, "vllm", None)
    if set(data) == {"action"}:
        if action == "status":
            return {"active": active.public() if active else None, "port": _port()}
        if action == "list":
            port = _port()
            rows = _catalog(port)
            return {"port": port, "models": [{k: r[k] for k in ("model", "context", "version")}
                                            for r in rows.values()]}
    if action == "disconnect" and set(data) == {"action", "binding"}:
        if active is None or active.binding != data["binding"]:
            raise ValueError("本机连接已更改，请刷新后再试。")
        server.vllm = None
        return {"active": None}
    if action != "connect" or set(data) != {"action", "model"} or not _model_id(data.get("model")):
        raise ValueError("请先读取本机服务并选择有效的模型别名。")
    port = _port()
    entry = _catalog(port).get(data["model"])
    if not entry:
        raise ValueError("请选择当前 vLLM 服务实际提供的模型。")
    connection = Connection(port=port, binding=secrets.token_hex(16), **entry)
    probe = Measurement(connection, "probe")
    schema = {"type": "object", "properties": {"tool": {"type": "string", "enum": ["timing", "size"]}},
              "required": ["tool"], "additionalProperties": False}
    reply = probe.stream(connection.model, "按要求返回 JSON。", "查询 P95 耗时，选择 timing 工具。", schema)
    try:
        selection = parse_json(reply["answer"])
    except (TypeError, ValueError) as exc:
        raise Unavailable("vLLM 未按要求返回工具选择 JSON。") from exc
    if selection != {"tool": "timing"}:
        raise Unavailable("vLLM 已响应，结构化工具选择测试未通过。")
    server.vllm = connection
    return {"active": connection.public(), "probe": {**probe.row, "ms": reply["elapsed_ms"]}}


def resolve(server, mode, binding):
    if mode != "vllm":
        if binding is not None:
            raise ValueError("只有本机 vLLM 模式可以携带连接编号。")
        return None
    active = getattr(server, "vllm", None)
    if not active or active.binding != binding:
        raise ValueError("请在诊断评测页连接本机 vLLM，再开始新对话。")
    return active


def _count(n):
    return n if type(n) is int and 0 <= n <= 10**9 else None


class Measurement:
    """No prompts, paths, reasoning text or credentials in the diagnostic counters."""

    def __init__(self, connection, stage):
        self.connection = connection
        self.start = time.monotonic()
        self.row = dict(stage=stage, requested=False, completed=False, first_text_ms=None,
                        prompt_tokens=None, completion_tokens=None)

    def sent(self):
        self.row["requested"] = True

    def usage(self, prompt, completion):
        self.row.update(prompt_tokens=_count(prompt), completion_tokens=_count(completion))

    def stream(self, model, system, prompt, schema):
        conn = self.connection
        conn.check(model)
        request = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 320, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "diagnosis", "schema": schema}},
        }
        sent = time.monotonic()
        with _response(conn.port, "/v1/chat/completions", body=request, mark=self.sent) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise Unavailable("vLLM 没有返回流式事件。")
            text = self._read(response, sent, model)
        self.row["completed"] = True
        return {"mode": "llm", "model": model, "answer": text,
                "elapsed_ms": round((time.monotonic() - sent) * 1000)}

    def _read(self, response, sent, model):
        parts = []
        size = 0
        stopped = usage_seen = False
        request_id = None
        while True:
            line = response.readline(65537)
            size += len(line)
            if not line or len(line) > 65536 or size > _LIMIT or time.monotonic() - sent > 90:
                raise Unavailable("vLLM 事件流中断、超时或超出长度限制。")
            line = line.strip()
            if not line or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                raise Unavailable("无法解析 vLLM 事件流。")
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            item = parse_json(raw)
            if not isinstance(item, dict) or item.get("model") != model or "error" in item:
                raise Unavailable("vLLM 返回的模型不一致或请求出错。")
            ident = item.get("id")
            if not isinstance(ident, str) or not ident or (request_id and ident != request_id):
                raise Unavailable("vLLM 响应编号不一致。")
            request_id = ident
            choices = item.get("choices")
            if not isinstance(choices, list) or len(choices) > 1 or usage_seen:
                raise Unavailable("vLLM 返回了多条或无效的候选回答。")
            if choices:
                choice = choices[0]
                if (stopped or not isinstance(choice, dict)
                        or type(choice.get("index")) is not int or choice["index"] != 0):
                    raise Unavailable("vLLM 流式回答顺序不正确。")
                delta = choice.get("delta")
                if not isinstance(delta, dict) or delta.get("tool_calls") or delta.get("function_call"):
                    raise Unavailable("此处只接受结构化文本。")
                chunk = delta.get("content")
                if chunk is not None:
                    if not isinstance(chunk, str):
                        raise Unavailable("vLLM 返回了非文本内容。")
                    if chunk:
                        if not parts:
                            self.row["first_text_ms"] = round((time.monotonic() - sent) * 1000, 1)
                        parts.append(chunk)
                if choice.get("finish_reason") is not None:
                    if choice["finish_reason"] != "stop":
                        raise Unavailable("模型回答被截断，请检查上下文和输出长度。")
                    stopped = True
            usage = item.get("usage")
            if usage is not None:
                if not stopped or not isinstance(usage, dict):
                    raise Unavailable("vLLM 用量信息顺序不正确。")
                usage_seen = True
                self.usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
        text = "".join(parts).strip()
        if not stopped or not text or re.search(r"</?think>|[\ud800-\udfff]", text, re.I):
            raise Unavailable("没有读到完整的 vLLM 最终回答。")
        return text


@contextmanager
def turn(connection, model):
    start = time.monotonic()
    metrics = {
        "provider": "vllm" if connection else "ollama" if model else "none",
        "model": model or None, "calls": [],
    }
    if connection:
        metrics["version"] = connection.version
    token = _CURRENT.set((connection, metrics["calls"]))
    try:
        yield metrics
    finally:
        _CURRENT.reset(token)
        metrics["elapsed_ms"] = round((time.monotonic() - start) * 1000)


@contextmanager
def measure(stage):
    current = _CURRENT.get()
    if current is None:
        yield
        return
    connection, calls = current
    call = Measurement(connection, stage)
    calls.append(call.row)
    try:
        with lab_help.diagnostic_call(call):
            yield
        call.row["completed"] = True
    finally:
        call.row["ms"] = round((time.monotonic() - call.start) * 1000)
