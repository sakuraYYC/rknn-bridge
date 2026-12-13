"""Optional arbitration for a dedicated loopback Ollama instance on a single small GPU."""

import http.client
import json
import os
import threading
from contextlib import contextmanager

from ..json_input import parse_json

SLOT = threading.Lock()


def shared():
    return os.environ.get("RKNN_LEARN_SHARE_OLLAMA") == "1"


def _call(port, route, payload=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        client.request(
            "POST" if payload else "GET",
            route,
            body=json.dumps(payload) if payload else None,
            headers={"Content-Type": "application/json"},
        )
        res = client.getresponse()
        if res.status != 200:
            raise ValueError("本机 Ollama 未能移交模型。")
        value = parse_json(res.read(65536).decode())
        if not isinstance(value, dict):
            raise ValueError("本机返回的模型信息不完整。")  # noqa: TRY004 - invalid protocol payload
        return value
    finally:
        client.close()


def _release(base):
    from ..lab_help import _port, is_local, model_info
    from .ollama import checked_name

    port = _port()
    try:
        running = _call(port, "/api/ps").get("models", [])
    except (ConnectionRefusedError, FileNotFoundError):
        return
    for item in running:
        if not is_local(item):
            continue
        try:
            name = checked_name(item.get("name"))
        except ValueError:
            continue
        info = model_info(name)
        if not is_local(info) or not any(
            line.startswith("FROM ") and line.rstrip().rstrip('"').endswith("sha256-" + base)
            for line in info.get("modelfile", "").splitlines()
        ):
            continue
        # Never unload unrelated weights or ask Ollama to fetch a new model.
        result = _call(port, "/api/generate", {"model": name, "stream": False, "keep_alive": 0})
        if not is_local(result) or result.get("done") is not True:
            raise ValueError("本机模型尚未释放显存。")
        return


@contextmanager
def dedicated(base):
    if not shared():
        yield
        return
    if not SLOT.acquire(timeout=10):
        raise RuntimeError("本机模型正用于其他任务。")
    try:
        _release(base)
        yield
    finally:
        SLOT.release()
