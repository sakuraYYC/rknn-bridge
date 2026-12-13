"""Retrieve evidence from the bundled guide. Optional generation via local Ollama."""

import http.client
import json
import os
import re
import time

from .json_input import parse_json
from .knowledge_base import bundled

MAX_RESPONSE = 2 * 1024 * 1024


class ModelUnavailable(RuntimeError):
    """A short local diagnostic that can be displayed alongside retrieved sources."""


def _retrieve(question, *, titles=None):
    return bundled().search(question[:1000], k=2, titles=titles)


def _generate(question, sources, model):
    passages = "\n\n".join(f"【{s['title']}】{s['excerpt']}" for s in sources)
    system = ("你是 RKNN 工程手册助手。仅依据提供的手册，用两三句中文直接回答。"
              "依据不足请说明。不要声称已测量当前录音或开发板。")
    return chat(model, system, f"手册摘录\n{passages}\n\n用户问题\n{question}")


def _port():
    port = os.environ.get("RKNN_LAB_OLLAMA_PORT", "11434").strip()
    if not (port.isascii() and port.isdigit() and len(port) <= 5 and 1 <= int(port) <= 65535):
        raise ModelUnavailable("RKNN_LAB_OLLAMA_PORT 需为 1 到 65535 之间的本机端口。")
    return int(port)


def model_info(model=None):
    port = _port()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        if model is None:
            connection.request("GET", "/api/tags")
        else:
            connection.request(
                "POST", "/api/show", json.dumps({"model": model}), {"Content-Type": "application/json"}
            )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"本机 Ollama 返回 HTTP {response.status}，请重新读取模型清单。")
        raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise ValueError("本机模型清单或元数据超过 2 MiB。")
        data = parse_json(raw.decode())
        if not isinstance(data, dict):
            raise ValueError("请检查本机 Ollama 响应格式。")
        return data
    except (OSError, http.client.HTTPException) as exc:
        raise ValueError(
            f"无法连接本机 Ollama 端口 {port}。请确认服务已启动，或继续使用本地规则。"
        ) from exc
    finally:
        connection.close()


def is_local(entry):
    return isinstance(entry, dict) and all(entry.get(key) in (None, "") for key in ("remote_host", "remote_model"))


def chat(model, system, prompt, schema=None):
    from .learning import handoff
    if not handoff.shared():
        return _chat(model, system, prompt, schema)
    if not handoff.SLOT.acquire(blocking=False):
        raise ModelUnavailable("本机显存正在用于量化学习，暂时由本地规则回答。")
    try:
        return _chat(model, system, prompt, schema)
    finally:
        handoff.SLOT.release()


def _chat(model, system, prompt, schema=None):
    if re.search(r"(^|[:./_-])cloud(?:$|[:./_-])", model, re.IGNORECASE):
        raise ModelUnavailable("离线工作台不使用 cloud 模型，请指定已下载的本地模型。")
    # An alias can point at a remote model or change after the picker test.
    # Send only the name until the local server has described this exact model.
    try:
        details = model_info(model)
    except ValueError as exc:
        raise ModelUnavailable("无法确认本机模型，请检查服务端口和 ollama list。") from exc
    capabilities = details.get("capabilities")
    if not is_local(details) or not isinstance(capabilities, list) or "completion" not in capabilities:
        raise ModelUnavailable("仅使用已确认的本地文本生成模型。本次未发送问题。")
    body = {"model": model, "stream": False, "options": {"temperature": 0, "num_predict": 256},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    # Qwen3 otherwise spends the small structured-response budget on thinking.
    if model.split(":", 1)[0].lower() in {"qwen3", "qwen3.5"}:
        body["think"] = False
    if schema is not None:
        body["format"] = schema
        body["options"]["num_predict"] = 180
    started = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", _port(), timeout=120)
    try:
        conn.request("POST", "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 404:
            raise ModelUnavailable(f"请用 ollama list 检查本机是否已安装 {model}。")
        if response.status != 200:
            raise ModelUnavailable(f"Ollama 返回 HTTP {response.status}。")
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError("响应过长")
        data = parse_json(raw)
        if not is_local(data):
            raise ModelUnavailable("本机服务返回了远程模型标记，已丢弃结果。")
        content = data["message"]["content"]
        name = data["model"]
        if (data.get("done") is not True or data.get("done_reason") == "length"
                or not isinstance(name, str) or not name.strip()):
            raise ValueError("模型响应缺少完成标记或模型名。")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型返回空文本。")
        (name + content).encode("utf-8")
        return {"mode": "llm", "answer": content.strip(), "model": name,
                "elapsed_ms": round((time.perf_counter() - started) * 1000)}
    finally:
        conn.close()


def with_model(result, model, generate, *args):
    model = (os.environ.get("RKNN_LAB_OLLAMA_MODEL", "") if model is None else model).strip()
    if not model:
        return result
    try:
        result.update(generate(*args, model))
    except ModelUnavailable as exc:
        result["fallback_reason"] = str(exc)
    except TimeoutError:
        result["fallback_reason"] = "等待本机 Ollama 回答超时。"
    except OSError:
        result["fallback_reason"] = f"无法连接本机 Ollama，请检查 {_port()} 端口上的服务。"
    except (http.client.HTTPException, ValueError, KeyError, TypeError, RecursionError):
        result["fallback_reason"] = "本机模型返回的回答不完整或无法核对。"
    return result


def answer(question, model=None):
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
        raise ValueError("问题长度须为 1 到 1000 个字符。")
    sources = _retrieve(question)
    if not sources:
        return {"mode": "extractive", "sources": [], "answer": "手册中未找到匹配内容。可询问削波、采样率或量化误差。"}
    result = {"mode": "extractive", "sources": sources, "answer": sources[0]["excerpt"]}
    return with_model(result, model, _generate, question, sources)
