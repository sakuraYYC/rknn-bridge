"""Local HTTP entry point for the voice input laboratory."""

import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .lab_audio import clean_metrics, compare_audio
from .lab_report import summarize_report
from .lab_review import audio_case, report_case, review
from .json_input import parse_json, read_json
from .knowledge_base import KnowledgeBase, bundled
from .study import decide, validate_study


MAX_WAV_BYTES = 8 * 1024 * 1024
PROBE_TIMEOUT = 10
INDEX = Path(__file__).with_name("lab_ui") / "index.html"
EXAMPLE = Path(__file__).with_name("lab_example.json")


class _Problem(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class _Records:
    """Bounded local snapshots. IDs expire after 30 minutes or a server restart."""

    def __init__(self):
        self.lock = threading.Lock()
        self.entries = OrderedDict()

    def put(self, kind, data):
        key = secrets.token_urlsafe(18)
        with self.lock:
            now = time.monotonic()
            while self.entries and (len(self.entries) >= 96 or next(iter(self.entries.values()))[0] <= now):
                self.entries.popitem(last=False)
            self.entries[key] = (now + 1800, kind, data)
        return key

    def get(self, key, kind):
        if not isinstance(key, str) or len(key) != 24:
            raise _Problem(400, "无效的记录编号。")
        with self.lock:
            item = self.entries.get(key)
            if item and item[0] > time.monotonic() and item[1] == kind:
                return item[2]
        raise _Problem(410, "记录已失效，请重新分析录音或导入报告。")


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
        clean_metrics(metrics)
        json.dumps(metrics, allow_nan=False)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise _Problem(502, "音频探针返回了无效指标，请核对探针版本。") from exc
    return {"metrics": metrics, "findings": _findings(metrics)}


class _Handler(BaseHTTPRequestHandler):
    server_version = "RKNN-Bridge-Lab"
    timeout = 15

    def handle(self):
        # Browsers can cancel pending report downloads when changing tabs.
        try:
            super().handle()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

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

    def _content_length(self, media_types, limit):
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
        return size

    def _body(self, media_types, limit):
        size = self._content_length(media_types, limit)
        try:
            content = self.rfile.read(size)
        except TimeoutError as exc:
            raise _Problem(408, "读取请求体超时。") from exc
        if len(content) != size:
            raise _Problem(400, "未收到完整的请求体。")
        return content

    def _read_json(self, limit=16384):
        content = self._body(("application/json",), limit)
        try:
            data = parse_json(content.decode("utf-8-sig"))
        except (ValueError, RecursionError) as exc:
            raise _Problem(400, "请求需要是 UTF-8 JSON 对象。") from exc
        if not isinstance(data, dict):
            raise _Problem(400, "请求需要是 JSON 对象。")
        return data

    def _finish_oversize(self):
        # A close with unread POST data on Windows can reset the connection,
        # hiding the 413 the browser should receive. Flush the response first,
        # then consume only a bounded amount of already arriving data.
        try:
            self.connection.shutdown(socket.SHUT_WR)
            until = time.monotonic() + 0.25
            remaining = MAX_WAV_BYTES + 65536
            while remaining and (timeout := until - time.monotonic()) > 0:
                self.connection.settimeout(timeout)
                block = self.rfile.read1(min(65536, remaining))
                if not block:
                    break
                remaining -= len(block)
        except OSError:
            pass

    def _report(self, data):
        try:
            report = summarize_report(data)
        except ValueError as exc:
            raise _Problem(422, str(exc)) from exc
        return self._store_report(report)

    def _store_report(self, report):
        return {"report_id": self.server.records.put("report", report), **report}

    def _study(self, data, *, benchmark=None):
        try:
            study = validate_study(data)
            return {"study_id": self.server.records.put("study", (study, benchmark)),
                    "study": study, "decision": decide(study)}
        except ValueError as exc:
            raise _Problem(422, str(exc)) from exc

    def _study_action(self, data, question=None):
        from .study_assistant import advise
        from .record_tools import ask_record

        if data.keys() - {"study_id", "limits"}:
            raise _Problem(400, "仅接受实验编号与复算约束。")
        study, benchmark = self.server.records.get(data.get("study_id"), "study")
        limits = data.get("limits", study["limits"])
        if not isinstance(limits, dict):
            raise _Problem(400, "请提供有效的实验约束。")
        try:
            if question is None:
                return decide(study, limits)
            record = self.server.library.for_study(question, study, benchmark, preview=limits != study["limits"])
            if record:
                return ask_record(record, question, self.server.model)
            return advise(self.server.knowledge, question, study, limits, self.server.model, benchmark=benchmark)
        except ValueError as exc:
            raise _Problem(422, str(exc)) from exc

    def _case_note(self, data, kind="study"):
        from .case_note import case_note, report_note

        key = kind + "_id"
        if data.keys() - {key, "name"}:
            raise _Problem(400, "案例仅接受原始记录编号与可选名称。")
        record = self.server.records.get(data.get(key), kind)
        try:
            if kind == "report":
                return report_note(record, data.get("name"))
            return case_note(record[0], data.get("name"))
        except ValueError as exc:
            raise _Problem(422, str(exc)) from exc

    def _audio_pair(self, data):
        current = self.server.records.get(data.get("audio_id"), "audio")
        if data.get("baseline_id") == data["audio_id"]:
            raise _Problem(400, "请用另一条诊断结果作为基线。")
        prior = self.server.records.get(data.get("baseline_id"), "audio")
        return current, prior

    def _review(self, data, question):
        records = self.server.records
        audio, baseline, report, output = (data.get(k) for k in ("audio_id", "baseline_id", "report_id", "output"))
        limit = data.get("max_rmse")
        if "max_rmse" in data and (report is None or output is None or limit is None):
            raise _Problem(400, "设置 RMSE 上限时请指定报告、单个输出和数值。")
        if report is not None:
            if audio is not None or baseline is not None:
                raise _Problem(400, "请单独选择录音或量化报告。")
            try:
                from .record_tools import intent, ask_record
                from .library import report_record
                summary = records.get(report, "report")
                if intent(question) in ("new_errors", "drift"):
                    entry = report_record(summary, output)
                    return ask_record(entry, question, self.server.model)
                case = report_case(summary, output, limit)
            except ValueError as exc:
                raise _Problem(400, str(exc)) from exc
        else:
            if output is not None:
                raise _Problem(400, "请先选择量化报告。")
            if baseline is None:
                case = audio_case(records.get(audio, "audio"), None)
            else:
                case = audio_case(*self._audio_pair(data))
        identity = (audio, baseline, report, output, limit)
        previous = None
        if data.get("previous_id") is not None:
            old_identity, previous = records.get(data["previous_id"], "answer")
            if old_identity != identity:
                raise _Problem(400, "输入已变化，请基于新数据重新提问。")
        result = review(question, case, self.server.model, previous)
        turn = {"问题": question[:250], "回答": result["answer"][:350], "建议": result["actions"][0]["title"]}
        result["answer_id"] = records.put("answer", (identity, turn))
        return result

    def _ask(self, *, structured=False):
        from .lab_help import answer

        data = self._read_json()
        context_keys = ({"study_id", "limits", "record_id"} if structured else
                        {"audio_id", "baseline_id", "report_id", "output", "previous_id", "max_rmse"})
        if data.keys() - context_keys - {"question"}:
            raise _Problem(400, "提问参数无效，请使用已生成的诊断或报告编号。")
        question = data.get("question")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
            raise _Problem(400, "question 需要包含 1 到 1000 个字符。")
        try:
            question.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _Problem(400, "问题格式无效，请使用有效的 Unicode 文本。") from exc
        if not self.server.question_slot.acquire(blocking=False):
            raise _Problem(429, "诊断助手正在处理另一个问题，请稍后重试。")
        try:
            if structured:
                from .rag import ask
                if "record_id" in data:
                    from .record_tools import ask_record
                    if set(data) != {"record_id", "question"}:
                        raise _Problem(400, "每次只能选择一个实验上下文。")
                    record = self._library_record(data["record_id"])
                    try:
                        return ask_record(record, question.strip(), self.server.model)
                    except ValueError as exc:
                        raise _Problem(422, str(exc)) from exc
                if context_keys.intersection(data):
                    data.pop("question")
                    return self._study_action(data, question.strip())
                return ask(self.server.knowledge, question.strip(), self.server.model)
            if context_keys.intersection(data):
                return self._review(data, question.strip())
            return answer(question.strip(), model=self.server.model)
        finally:
            self.server.question_slot.release()

    def _library_record(self, key):
        try:
            return self.server.library.get(key)
        except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, StopIteration) as exc:
            raise _Problem(422, "记录不存在或证据已变化，请刷新实验库。") from exc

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
            elif route in ("/study.js", "/study.css", "/sweep.js", "/library.js"):
                media = "text/css" if route.endswith(".css") else "text/javascript"
                self._send(200, INDEX.with_name(route[1:]).read_bytes(), media + "; charset=utf-8")
            elif route == "/api/library":
                self._json(200, {"records": self.server.library.index()})
            elif route.startswith("/api/library/"):
                from .library import describe
                try:
                    self._json(200, describe(self._library_record(route[len("/api/library/"):])))
                except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                    raise _Problem(422, "无法验证完整的记录字段。") from exc
            elif route == "/api/health":
                probe = self.server.probe
                status = {"probe_available": bool(probe and os.access(probe, os.X_OK))}
                if self.server.model:
                    status["model"] = self.server.model
                self._json(200, status)
            elif route == "/api/report/demo":
                self._json(200, self._report(json.loads(EXAMPLE.read_text(encoding="utf-8"))))
            elif route == "/api/report/mnist":
                # Only the packaged, aggregated snapshot skips per-example
                # recomputation. Never accept a summary via the upload route.
                audit = read_json(EXAMPLE.with_name("lab_mnist.json"))
                self._json(200, self._store_report(audit["report"]))
            elif route == "/api/study/mnist":
                audit = read_json(EXAMPLE.with_name("lab_mnist.json"))
                self._json(200, {**self._study(audit["study"]), "holdout_report": audit.get("holdout")})
            elif route == "/api/study/demo":
                self._json(200, self._study(read_json(EXAMPLE.with_name("lab_study.json"))))
            elif route == "/api/study/digits" or route.startswith("/api/study/digits/"):
                from .lab_sweep import digits
                scale = "32" if route == "/api/study/digits" else route.rsplit("/", 1)[-1]
                if route.count("/") > 4:
                    raise _Problem(404, "未找到实验。")
                try:
                    demo, test, sweep = digits(scale)
                except ValueError as exc:
                    raise _Problem(422, str(exc)) from exc
                self._json(200, {**self._study(demo, benchmark=test), "test": test, "sweep": sweep})
            elif route == "/api/study/sweep":
                self._send(200, EXAMPLE.with_name("lab_digits.json").read_bytes(), "application/json; charset=utf-8")
            elif route == "/api/knowledge":
                self._json(200, self.server.knowledge.info())
            elif route == "/api/knowledge/schema":
                self._json(200, read_json(EXAMPLE.with_name("lab_contract.json")))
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
                    record = {"metrics": clean_metrics(result["metrics"]), "findings": result["findings"]}
                    result["audio_id"] = self.server.records.put("audio", record)
                except OSError as exc:
                    raise _Problem(500, "无法暂存或清理录音，请检查临时目录的空间和权限。") from exc
                finally:
                    self.server.analysis_slots.release()
            elif route == "/api/compare":
                current, prior = self._audio_pair(self._read_json())
                result = compare_audio(current["metrics"], prior["metrics"])
            elif route == "/api/report":
                result = self._report(self._read_json(2 * 1024 * 1024))
            elif route == "/api/report/case":
                result = self._case_note(self._read_json(), "report")
            elif route == "/api/study":
                result = self._study(self._read_json(2 * 1024 * 1024))
            elif route == "/api/library/schedule":
                try:
                    result = self.server.library.schedule(self._read_json())
                except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
                    raise _Problem(422, "需要同级且已验收的不同模型，请核对核心掩码、顺序和预算。") from exc
            elif route == "/api/study/review":
                result = self._study_action(self._read_json(128 * 1024))
            elif route == "/api/study/case":
                result = self._case_note(self._read_json())
            elif route == "/api/knowledge/ask":
                result = self._ask(structured=True)
            elif route == "/api/ask":
                result = self._ask()
            else:
                raise _Problem(404, "未找到接口。")
            self._json(200, result)
        except _Problem as exc:
            self._json(exc.status, {"error": str(exc)})
            if exc.status == 413:
                self._finish_oversize()


def create_server(port=8765, probe=None, model=None, knowledge_dir=None, library=None, *,
                  server_class=ThreadingHTTPServer, handler_class=_Handler):
    from .library import Library
    catalog = Library(library)
    command = "rknn-audio-probe"
    if probe is not None:
        path = Path(probe)
        command = os.fspath(path.absolute() if path.is_file() else path)
    executable = shutil.which(command)
    if probe is not None and executable is None:
        raise ValueError(f"找不到音频探针可执行文件：{probe}")
    knowledge = KnowledgeBase(knowledge_dir) if knowledge_dir else bundled()
    server = server_class(("127.0.0.1", port), handler_class)
    server.knowledge = knowledge
    server.probe = os.path.abspath(executable) if executable is not None else None
    server.model = model if model is not None else os.environ.get("RKNN_LAB_OLLAMA_MODEL")
    server.analysis_slots = threading.BoundedSemaphore(2)
    server.question_slot = threading.BoundedSemaphore(1)
    server.records = _Records()
    server.library = catalog
    return server


def serve(port=8765, probe=None, model=None, knowledge_dir=None, library=None):
    with create_server(port, probe, model, knowledge_dir, library) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
