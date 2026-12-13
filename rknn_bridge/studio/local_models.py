"""Explicit loopback-only Ollama discovery and session-level activation. Never pull a model."""

import http.client
import re

from ..lab_help import is_local as _local
from ..lab_help import model_info as _request
from .files import SHA
from .review import _router

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)*(?::[A-Za-z0-9_.-]+)?")
TEST_QUESTION = "目标芯片和输入预处理是什么？"


def installed(*, include_embedding=False):
    entries = _request().get("models")
    if not isinstance(entries, list):
        raise ValueError("本机服务未返回 Ollama 模型清单。")
    models = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        size = item.get("size")
        digest = item.get("digest")
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 200
            or not NAME.fullmatch(name)
            or not _local(item)
            or re.search(r"(^|[:./_-])cloud(?:$|[:./_-])", name, re.I)
            or type(size) is not int
            or not 0 < size < 2**53
            or not isinstance(digest, str)
            or not SHA.fullmatch(digest)
            or item.get("capabilities")
            and "completion" not in item["capabilities"]
            and not (include_embedding and "embedding" in item["capabilities"])
        ):
            continue
        models.append({"name": name, "bytes": size, "digest": digest})
    return sorted(models, key=lambda m: m["name"])


def activate(server, data):
    name = data.get("name")
    if not isinstance(name, str) or set(data) != {"name", "digest", "current"}:
        raise ValueError("请先读取并选择一个本机模型。")
    if (server.model or "") != data["current"]:
        raise ValueError("另一个窗口已更换问答模型，请刷新。")
    if not name and data["digest"] == "":
        server.model = ""
        return {"model": "", "mode": "rules"}
    match = next((m for m in installed() if name == m["name"] and m["digest"] == data["digest"]), None)
    if not match:
        raise ValueError("模型已移除、发生变化或不属于本机模型清单。请刷新清单。")
    details = _request(name)
    if not _local(details) or "completion" not in details.get("capabilities", []):
        raise ValueError("只支持 Ollama 本机文本生成模型。请检查模型类型或服务版本。")
    try:
        reply = _router(TEST_QUESTION, name)
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        RecursionError,
    ) as exc:
        raise ValueError(
            "模型未通过结构化问答测试。请检查内存、服务版本或换用其他本地模型。原设置保持不变。"
        ) from exc
    if reply.get("model") != name or reply.get("mode") != "llm" or reply.get("tools") != ["recipe"]:
        raise ValueError("模型未正确识别输入配置问题，仍保留原问答设置。")
    if match not in installed():
        raise ValueError("试跑期间模型发生了变化，请重新选择。")
    server.model = name
    return {
        "model": name,
        "mode": "llm",
        "digest": match["digest"],
        "elapsed_ms": reply.get("elapsed_ms"),
        "operation": "recipe",
        "question": TEST_QUESTION,
    }
