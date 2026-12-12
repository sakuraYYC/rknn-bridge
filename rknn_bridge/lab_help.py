"""Retrieve evidence from the bundled guide. Optional generation via local Ollama."""

import http.client
import json
import os
import re
import time

from .knowledge_base import bundled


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


def chat(model, system, prompt, schema=None):
    if re.search(r"(^|[:./_-])cloud(?:$|[:./_-])", model, re.IGNORECASE):
        raise ModelUnavailable("离线工作台不使用 cloud 模型，请指定已下载的本地模型。")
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
        data = json.loads(raw)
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
