"""Retrieve evidence from the bundled guide. Optional generation via local Ollama."""

import http.client
import json
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar

from .json_input import parse_json
from .knowledge_base import bundled

MAX_RESPONSE = 2 * 1024 * 1024
_subject = ContextVar("review_subject", default="")
_diagnostic = ContextVar("diagnostic_call", default=None)


@contextmanager
def diagnostic_call(scope):
    """Bind one synchronous diagnostic request, never the workspace or the process."""
    token = _diagnostic.set(scope)
    try:
        yield
    finally:
        _diagnostic.reset(token)


class ModelUnavailable(RuntimeError):
    """A short local diagnostic that can be displayed alongside retrieved sources."""


def model_key(name):
    value = name.lower().rsplit("/", 1)[-1].removesuffix(".gguf")
    value = re.sub(r"^(deepseek[-_]r1)[-_]distill[-_](?:qwen|llama)(?=[-_:])", r"\1", value)
    value = re.split(r"[-_:](?:instruct|chat|q[0-9]|latest|fp16|bf16)", value)[0]
    return re.sub(r"[^a-z0-9.]", "", value)


@contextmanager
def reviewing(name):
    """Identify the measured model for this request only, including concurrent Studio clients."""
    token = _subject.set(model_key(name))
    try:
        yield
    finally:
        _subject.reset(token)


def _check_reviewer(model, details):
    subject = _subject.get()
    if not subject:
        return
    info = details.get("model_info", {})
    if not isinstance(info, dict):
        raise ModelUnavailable("无法核对解释模型的元数据。")
    labels = [model, info.get("general.name", "")]
    base, size = info.get("general.basename"), info.get("general.size_label")
    if isinstance(base, str) and isinstance(size, str):
        labels.append(f"{base}-{size}")
    if any(isinstance(name, str) and model_key(name) == subject for name in labels):
        raise ModelUnavailable("本机模型元数据与被测模型重合，请改用独立的解释模型。")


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
    call = _diagnostic.get()
    if call is not None and call.connection is not None:
        return call.stream(model, system, prompt, schema)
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
    _check_reviewer(model, details)
    body = {"model": model, "stream": False, "options": {"temperature": 0, "num_predict": 256},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    # Keep the structured-response budget for the answer, including on renamed local R1 models.
    family = model.rsplit("/", 1)[-1].split(":", 1)[0].lower()
    if family in {"qwen3", "qwen3.5"} or ("thinking" in capabilities and family != "gpt-oss"):
        body["think"] = False
    if schema is not None:
        body["format"] = schema
        body["options"]["num_predict"] = 180
    # Some R1 templates always prefill an open thinking block, even with think=false.
    # Use the tokenizer's role markers only when the installed local template confirms both.
    template = details.get("template")
    raw_r1 = (
        "thinking" in capabilities and isinstance(template, str)
        and all(marker in template for marker in ("<｜User｜>", "<｜Assistant｜>"))
    )
    route = "/api/chat"
    if raw_r1:
        route = "/api/generate"
        body.pop("messages")
        body.pop("think", None)
        def escape(text):
            return text.replace("<｜", "＜｜").replace("<think>", "＜think＞").replace("</think>", "＜/think＞")
        body.update(raw=True, prompt=(
            "<｜User｜>" + escape(system) + "\n" + escape(prompt)
            + "<｜Assistant｜><think>\n\n</think>\n\n"
        ))
    started = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", _port(), timeout=120)
    try:
        call = _diagnostic.get()
        if call is not None:
            call.sent()
        conn.request("POST", route, json.dumps(body).encode(), {"Content-Type": "application/json"})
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
        content = data["response"] if raw_r1 else data["message"]["content"]
        name = data["model"]
        if (data.get("done") is not True or data.get("done_reason") == "length"
                or not isinstance(name, str) or not name.strip()):
            raise ValueError("模型响应缺少完成标记或模型名。")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型返回空文本。")
        if name not in (model, model + ":latest"):
            raise ValueError("响应模型与选择的本机模型不一致。")
        content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, count=1, flags=re.S)
        if not content.strip() or re.search(r"</?think>", content, re.I):
            raise ValueError("本机模型没有返回完整的最终答案。")
        (name + content).encode("utf-8")
        if call is not None:
            call.usage(data.get("prompt_eval_count"), data.get("eval_count"))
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
