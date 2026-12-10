"""Local HTTP entry point for the voice input laboratory."""

import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


MAX_WAV_BYTES = 8 * 1024 * 1024
PROBE_TIMEOUT = 10
INDEX = Path(__file__).with_name("lab_ui") / "index.html"


class _Problem(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def _findings(metrics):
    findings = []
    if metrics["clipped_fraction"] >= 0.01:
        findings.append("至少 1% 的样本达到 PCM 满幅，可能存在削波。建议降低麦克风增益后重新录制。")
    if metrics["rms_dbfs"] <= -120:
        findings.append("信号达到探针的 -120 dBFS 测量下限。请检查麦克风、输入通道和静音设置。")
    elif metrics["rms_dbfs"] < -40:
        findings.append("整段 RMS 低于 -40 dBFS。请检查麦克风距离，并观察录音是否包含过长的停顿。")
    if metrics["sample_rate_hz"] != 16000:
        findings.append("采样率与 16 kHz 模型输入不匹配。若目标模型要求 16 kHz，请在送入模型前重采样。")
    if not findings:
        findings.append("通过当前三项检查：削波比例低于 1%，整段 RMS 至少为 -40 dBFS，采样率为 16 kHz。")
    return findings


def _analyze(probe, content):
    with tempfile.TemporaryDirectory(prefix="rknn-audio-") as directory:
        wav = Path(directory) / "input.wav"
        wav.write_bytes(content)
        try:
            run = subprocess.run([probe, str(wav)], capture_output=True, timeout=PROBE_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise _Problem(504, "音频分析超时，请缩短录音并重试。") from exc
        except OSError as exc:
            raise _Problem(503, "无法启动音频探针，请核对可执行文件路径与权限。") from exc
    if run.returncode:
        detail = run.stderr.decode("utf-8", errors="replace").strip()[:400]
        raise _Problem(422, f"WAV 分析失败：{detail or '请检查文件格式。'}")
    try:
        metrics = json.loads(run.stdout)
        for key in ("duration_ms", "sample_rate_hz", "rms_dbfs", "peak_dbfs", "clipped_fraction",
                    "active_frame_fraction"):
            if type(metrics[key]) not in (float, int) or not math.isfinite(metrics[key]):
                raise ValueError(key)
        json.dumps(metrics, allow_nan=False)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise _Problem(502, "音频探针返回了无效指标，请核对探针版本。") from exc
    return {"metrics": metrics, "findings": _findings(metrics)}


class _Handler(BaseHTTPRequestHandler):
    server_version = "RKNN-Bridge-Lab"
    timeout = 15

    def _send(self, status, content, media_type):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status, value):
        self._send(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _check_local(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update(("127.0.0.1", "localhost"))
        host = self.headers.get_all("Host", [])
        if len(host) != 1 or host[0].lower() not in hosts:
            raise _Problem(403, "请使用工作台显示的本机地址访问。")
        origins = self.headers.get_all("Origin", [])
        if origins and origins != ["http://" + host[0].lower()]:
            raise _Problem(403, "此接口仅接受来自本机工作台的请求。")

    def _body(self, media_types, limit):
        if self.headers.get("Transfer-Encoding"):
            raise _Problem(400, "请使用 Content-Length 指定请求大小。")
        if self.headers.get_content_type() not in media_types:
            raise _Problem(415, "请求类型需要为 " + " 或 ".join(media_types))
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            raise _Problem(411, "请求缺少 Content-Length。")
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise _Problem(400, "Content-Length 格式无效。")
        length = lengths[0].lstrip("0") or "0"
        if len(length) > len(str(limit)) or int(length) > limit:
            raise _Problem(413, f"请求体超过 {limit} 字节。")
        size = int(length)
        if not size:
            raise _Problem(400, "请求内容为空。")
        try:
            content = self.rfile.read(size)
        except TimeoutError as exc:
            raise _Problem(408, "读取请求体超时。") from exc
        if len(content) != size:
            raise _Problem(400, "未收到完整的请求体。")
        return content

    def _ask(self):
        from .lab_help import answer

        content = self._body(("application/json",), 16384)
        try:
            data = json.loads(content.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise _Problem(400, "请求需要是 UTF-8 JSON 对象。") from exc
        question = data.get("question") if isinstance(data, dict) else None
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
            raise _Problem(400, "question 需要包含 1 到 1000 个字符。")
        try:
            question.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _Problem(400, "问题格式无效，请使用有效的 Unicode 文本。") from exc
        if not self.server.question_slot.acquire(blocking=False):
            raise _Problem(429, "文档助手正在处理另一个问题，请稍后重试。")
        try:
            return answer(question.strip(), model=self.server.model)
        finally:
            self.server.question_slot.release()

    def do_GET(self):
        try:
            self._check_local()
            route = self.path.partition("?")[0]
            if route == "/":
                try:
                    page = INDEX.read_bytes()
                except OSError as exc:
                    raise _Problem(500, "无法读取工作台页面。请检查安装包中的 lab_ui/index.html。") from exc
                self._send(200, page, "text/html; charset=utf-8")
            elif route == "/api/health":
                probe = self.server.probe
                self._json(200, {"probe_available": bool(probe and os.access(probe, os.X_OK))})
            else:
                raise _Problem(404, "未找到接口。")
        except _Problem as exc:
            self._json(exc.status, {"error": str(exc)})

    def do_POST(self):
        try:
            self._check_local()
            route = self.path.partition("?")[0]
            if route == "/api/analyze":
                if self.server.probe is None:
                    raise _Problem(503, "请先构建 rknn-audio-probe，并通过 --probe 指定可执行文件。")
                if not self.server.analysis_slots.acquire(blocking=False):
                    raise _Problem(429, "已有音频正在分析，请稍后重试。")
                try:
                    content = self._body(("audio/wav", "audio/x-wav", "audio/wave"), MAX_WAV_BYTES)
                    result = _analyze(self.server.probe, content)
                except OSError as exc:
                    raise _Problem(500, "无法暂存或清理录音，请检查临时目录的空间和权限。") from exc
                finally:
                    self.server.analysis_slots.release()
            elif route == "/api/ask":
                result = self._ask()
            else:
                raise _Problem(404, "未找到接口。")
            self._json(200, result)
        except _Problem as exc:
            self._json(exc.status, {"error": str(exc)})


def create_server(port=8765, probe=None, model=None):
    command = "rknn-audio-probe"
    if probe is not None:
        path = Path(probe)
        command = os.fspath(path.absolute() if path.is_file() else path)
    executable = shutil.which(command)
    if probe is not None and executable is None:
        raise ValueError(f"找不到音频探针可执行文件：{probe}")
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.probe = os.path.abspath(executable) if executable is not None else None
    server.model = model
    server.analysis_slots = threading.BoundedSemaphore(2)
    server.question_slot = threading.BoundedSemaphore(1)
    return server


def serve(port=8765, probe=None, model=None):
    with create_server(port, probe, model) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
