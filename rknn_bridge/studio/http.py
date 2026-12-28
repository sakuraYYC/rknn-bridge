"""Session-bound local HTTP API. Studio is explicitly enabled, never exposed by voice-lab."""

import json
import secrets
import shutil
import sys
import tempfile
import threading
import webbrowser
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

from .. import __version__, lab_server
from ..lab_server import _Problem
from .bundle import artifact_path, build_bundle
from .compare import compare
from .files import MAX_MODEL, MAX_SAMPLE, MAX_SOURCES, MIB, space
from .health import EnvironmentProbe, diagnose, targets
from .workspace import Workspace

WEB = Path(__file__).with_name("web")
STATIC = {
    "/": ("index.html", "text/html"),
    "/studio.css": ("studio.css", "text/css"),
    "/studio.js": ("studio.js", "text/javascript"),
    "/workspace.js": ("workspace.js", "text/javascript"),
    "/workspace.css": ("workspace.css", "text/css"),
    "/processor.svg": ("processor.svg", "image/svg+xml"),
    "/ui.js": ("ui.js", "text/javascript"),
    "/results.js": ("results.js", "text/javascript"),
    "/project.js": ("project.js", "text/javascript"),
    "/samples.js": ("samples.js", "text/javascript"),
    "/config.js": ("config.js", "text/javascript"),
    "/recipes.js": ("recipes.js", "text/javascript"),
    "/maintenance.js": ("maintenance.js", "text/javascript"),
    "/readiness.js": ("readiness.js", "text/javascript"),
    "/edge.js": ("edge.js", "text/javascript"),
    "/fleet.js": ("fleet.js", "text/javascript"),
    "/fieldwork.js": ("fieldwork.js", "text/javascript"),
    "/review.js": ("review.js", "text/javascript"),
    "/diagnostics.js": ("diagnostics.js", "text/javascript"),
    "/trace.js": ("trace.js", "text/javascript"),
    "/showcase.js": ("showcase.js", "text/javascript"),
    "/learning.js": ("learning.js", "text/javascript"),
    "/benchmark.js": ("benchmark.js", "text/javascript"),
    "/learning.css": ("learning.css", "text/css"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
    "/silicon.svg": ("silicon.svg", "image/svg+xml"),
    "/work.css": ("work.css", "text/css"),
}
BASE = "/api/studio/"
# Navigation can overlap a background stamp check. Serialize brief reads without
# retrying any mutation or waiting indefinitely on a large download.
READ_WAIT = 3.0


class StudioServer(ThreadingHTTPServer):
    workspace = None
    learning = None
    maintenance = None

    def server_close(self):
        super().server_close()
        if self.maintenance:
            self.maintenance.close()
        if self.learning:
            self.learning.close()
            self.learning = None
        if self.workspace:
            self.workspace.close()
            self.workspace = None


class Handler(lab_server._Handler):
    timeout = 45

    def end_headers(self):
        if self.path.partition("?")[0] in STATIC:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; object-src 'none'; base-uri 'none'; "
                "frame-ancestors 'none'; img-src 'self' blob: data:; form-action 'self'",
            )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def log_request(self, code="-", size="-"):
        if str(code).startswith(("4", "5")):
            self.log_message("%s %s", self.command, code)

    def do_GET(self):
        route = self.path.partition("?")[0]
        if route not in STATIC and route != "/lab" and not route.startswith(BASE):
            return super().do_GET()
        self.handle_studio(route, False)

    def do_POST(self):
        route = self.path.partition("?")[0]
        if not route.startswith(BASE):
            return super().do_POST()
        self.handle_studio(route, True)

    def _ask(self, *, structured=False):
        self.server.learning.pool.release()
        return super()._ask(structured=structured)

    def handle_studio(self, route, post):
        try:
            self._dispatch(route, post)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _dispatch(self, route, post):
        try:
            self._check_local()
            if not post and route == "/lab":
                self._send(200, lab_server.INDEX.read_bytes(), "text/html; charset=utf-8")
                return
            if not post and route in STATIC:
                name, media = STATIC[route]
                self._send(200, (WEB / name).read_bytes(), media + "; charset=utf-8")
                return
            if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
                raise _Problem(403, "请从本机转换工作台访问。")
            parts = route[len(BASE) :].split("/")
            if post:
                tokens = self.headers.get_all("X-RKNN-Session", [])
                if (
                    len(tokens) != 1
                    or not tokens[0].isascii()
                    or not secrets.compare_digest(tokens[0], self.server.token)
                ):
                    raise _Problem(403, "工作台会话已变化，请刷新页面。")
                result = self._post(parts)
            else:
                result = self._get(parts)
            if result is not None:
                self._json(200, result)
        except _Problem as error:
            self._json(error.status, {"error": str(error)})
            if error.status == 413:
                self._finish_oversize()
        except (FileNotFoundError, NotADirectoryError):
            self._json(404, {"error": "找不到项目、任务或所选产物。请刷新或检查归档。"})
        except TimeoutError:
            self._json(408, {"error": "请求超时，请检查本机连接并重试。"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except (ValueError, RuntimeError) as error:
            self._json(422, {"error": str(error)[:640]})
        except (IndexError, TypeError, KeyError, OverflowError, AttributeError):
            self._json(422, {"error": "数据格式与工作台要求不符。请检查名称、数值和维度。"})
        except OSError:
            self._json(500, {"error": "无法访问工作区，请检查可用空间和读写权限。"})

    def _get(self, parts):
        space = self.server.workspace
        if (parts[:1] == ["learning"] and parts not in (["learning"], ["learning","benchmark"])
                and self.server.learning.unavailable):
            raise ValueError(self.server.learning.unavailable)
        match parts:
            case ["learning"]:
                return self.server.learning.view()
            case ["learning", "activity"]:
                return self.server.learning.progress()
            case ["learning", "models"]:
                return self.server.learning.registry.available()
            case ["learning", "compare"]:
                return self.server.learning.registry.compare()
            case ["learning", "benchmark"]:
                from ..learning import matrix
                return matrix.bundled()
            case ["learning", "round", version]:
                return self.server.learning.store.checked(version)
            case ["learning", "review", version, scope]:
                return self.server.learning.store.review(version, scope)
            case ["workspace"]:
                return self.server.maintenance.overview()
            case ["home"]:
                return {
                    **space.catalog(),
                    "session": self.server.token,
                    "version": __version__,
                    "targets": targets(),
                    "model": self.server.model,
                    "probe": bool(self.server.probe),
                    "portable": bool(getattr(sys, "frozen", False)),
                    "limits": {"model": MAX_MODEL, "sample": MAX_SAMPLE, "count": MAX_SOURCES},
                }
            case ["projects", pid]:
                return space.project(pid)
            case ["projects", pid, "recipes"]:
                from .recipe_book import recipes

                return recipes(space, pid)
            case ["schedules"] | ["schedules", _] | ["schedules", _, "files", _]:
                return self._schedules(parts)
            case ["showcase"]:
                from .showcase import read

                result, edge, record = read()
                return {
                    "record": record,
                    "profile": edge["profile"],
                    "splits": result["dataset"]["splits"],
                }
            case ["jobs"]:
                with space.lock:
                    return {"jobs": space.jobs.view()}
            case ["spatial"]:
                from .spatial import read

                return read()
            case ["spatial", "files", name]:
                from .spatial import source

                with source(name).open("rb") as src:
                    self._transfer(src, name)
            case ["jobs", jid]:
                with space.lock:
                    return space.jobs.detail(jid)
            case ["jobs", jid, "tail"]:
                with space.lock:
                    return {"id": jid, "log": space.jobs.tail(jid)}
            case ["jobs", jid, "edge"]:
                return self._edge(jid)
            case ["jobs", jid, "field", batch, file]:
                from .fieldwork import download

                with space.download(jid) as (task, result):
                    with download(task, result, batch, file).open("rb") as src:
                        self._transfer(src, batch + "-" + file)
            case ["jobs", jid, "trace"] | ["jobs", jid, "trace", _, _]:
                from . import trace

                if not self.server.ingress.acquire(blocking=False):
                    raise _Problem(429, "正在处理其他样本，请稍后重试。")
                try:
                    with space.download(jid) as (task, result):
                        if len(parts) == 3:
                            return trace.index(task, result)
                        if not (parts[4].isascii() and parts[4].isdecimal() and len(parts[4]) <= 4):
                            raise ValueError("请指定一个有效的样本编号。")
                        return trace.preview(task, result, parts[3], int(parts[4]))
                finally:
                    self.server.ingress.release()
            case ["compare", left, right]:
                with space.lock:
                    return compare(space.jobs, left, right)
            case ["jobs", jid, "files", name]:
                self._download(jid, name)
            case _:
                raise _Problem(404, "没有此工作台接口。")

    def _filename(self):
        values = self.headers.get_all("X-File-Name", [])
        if len(values) != 1 or len(values[0]) > 2048 or not values[0].isascii():
            raise _Problem(400, "请提供经 URL 编码的文件名。")
        return unquote(values[0], errors="strict")

    def _post(self, parts):
        space = self.server.workspace
        match parts:
            case ["learning", action]:
                if not self.server.ingress.acquire(blocking=False):
                    raise _Problem(429, "正在导入数据，请稍后重试。")
                try:
                    return self.server.learning.post(action, self._read_json(8 * MIB if action == "import" else 4096))
                finally:
                    self.server.ingress.release()
            case ["models"] | ["projects", _, "samples"] | ["demo"] | ["projects", _, "preview"]:
                if not self.server.ingress.acquire(blocking=False):
                    raise _Problem(429, "有文件正在导入，请稍后重试。")
                try:
                    if parts == ["demo"]:
                        kind = self._read_json().get("kind", "image")
                        if kind not in ("image", "audio", "spatial", "learning"):
                            raise ValueError("请指定图像、大张量、三分支或音频示例。")
                        return space.create(demo=True if kind == "image" else kind)
                    if parts[-1] == "preview":
                        return space.preview(parts[1], self._read_json())
                    name = self._filename()
                    if parts == ["models"]:
                        n = self._content_length(("application/octet-stream",), MAX_MODEL)
                        return space.create(name, self.rfile, n)
                    content = self._body(("application/octet-stream",), MAX_SAMPLE)
                    return space.upload(parts[1], name, BytesIO(content), len(content))
                finally:
                    self.server.ingress.release()
            case ["assistant", "models" | "select" | "serving" | "evaluate" | "cases"]:
                from . import agent_eval, local_models, serving

                data = self._read_json(4096)
                if not self.server.question_slot.acquire(blocking=False):
                    raise _Problem(429, "本地问答正在处理其他请求，请稍后重试。")
                try:
                    if parts[1] == "serving":
                        return serving.configure(self.server, data)
                    if parts[1] == "cases":
                        if data:
                            raise ValueError("评测使用固定的实机回放题目。")
                        return agent_eval.catalog()
                    if parts[1] == "evaluate":
                        if data.get("index") == 0 and data.get("mode") != "facts":
                            self.server.learning.pool.release()
                        return agent_eval.evaluate(self.server, data)
                    if parts[1] == "models":
                        return {"models": local_models.installed(), "model": self.server.model or ""}
                    return local_models.activate(self.server, data)
                finally:
                    self.server.question_slot.release()
            case ["workspace", action]:
                return self.server.maintenance.operate(action, self._read_json(2048))
            case ["doctor"]:
                self._read_json()
                return self.server.doctor()
            case ["projects", pid, "recipes"]:
                from .recipe_book import recipes

                return recipes(space, pid, self._read_json(2 * MIB))
            case ["projects", pid, "preflight"]:
                return space.preflight(pid, self._read_json(2 * MIB), self.server.doctor)
            case ["projects", pid, "jobs"]:
                return space.submit(pid, self._read_json(2 * MIB))
            case ["projects", pid, "preset"]:
                from .files import state
                from .presets import inspect

                data = self._read_json(4 * MIB)
                project = space.project(pid)
                if type(data.get("revision")) is not int or data["revision"] != project["revision"]:
                    raise ValueError("项目已在其他窗口中变化，请刷新后再载入模板。")
                if set(data) == {"revision", "source"}:
                    from .presets import create

                    with space.download(data["source"]) as (parent, result):
                        preset = create(parent, result, state(parent.parent.parent))
                elif set(data) == {"revision", "preset"}:
                    preset = data["preset"]
                    if isinstance(preset, str):
                        # Keep integer-valued floats intact and reject duplicate keys before checking the digest.
                        from ..json_input import parse_json

                        preset = parse_json(preset)
                else:
                    raise ValueError("请选择一个历史任务或本机模板文件。")
                return inspect(project, preset)
            case ["projects", pid, "match"]:
                from .manifests import match

                data = self._read_json(4 * MIB)
                project = space.project(pid)
                if type(data.get("revision")) is not int or data["revision"] != project["revision"]:
                    raise ValueError("样本清单已变化，请刷新后重新匹配。")
                return match(project, data)
            case ["projects", pid, "edit"]:
                return space.edit(pid, self._read_json(128 * 1024))
            case ["jobs", jid, "cancel"]:
                self._read_json()
                with space.lock:
                    return space.jobs.cancel(jid)
            case ["schedules"]:
                return self._schedules(parts, self._read_json())
            case ["schedules", _, "result" | "pairs"]:
                return self._schedules(parts, self._body(("application/octet-stream",), 32 * MIB))
            case ["schedules", _, "purge"]:
                return self._schedules(parts, self._read_json())
            case ["schedules", ident, action] if action in ("ask", "verify-answer"):
                return self._review(ident, action, schedule=True)
            case ["jobs", jid, "ingest"]:
                return self._ingest(jid)
            case ["jobs", jid, "edge"]:
                return self._edge(jid, self._read_json(16 * MIB))
            case ["jobs", jid, "edge", action] if action in ("readback", "check", "profile"):
                from .edge import MAX_REPLAY

                if not self.server.ingress.acquire(blocking=False):
                    raise _Problem(429, "有文件正在导入，请稍后重试。")
                try:
                    limit = {"check": MAX_REPLAY, "profile": MIB, "readback": 16 * MIB}[action]
                    raw = self._body(("application/octet-stream",), limit)
                    return self._edge(jid, {"action": action, "raw": raw})
                finally:
                    self.server.ingress.release()
            case ["jobs", jid, action] if action in ("ask", "verify-answer"):
                return self._review(jid, action)
            case _:
                raise _Problem(404, "没有此工作台接口。")

    @contextmanager
    def _review_source(self, jid, schedule=False):
        if schedule:
            from .files import ID

            if jid != "case" and not ID.fullmatch(jid):
                raise ValueError("调度编号不合法。")
            yield self.server.workspace, jid, None
        elif jid == "showcase":
            from .showcase import CASE, read

            result, edge, _ = read()
            yield CASE, result, edge
        else:
            with self.server.workspace.download(jid) as (task, result):
                yield task, result, None

    def _review(self, jid, action, *, schedule=False):
        from ..json_input import canonical_digest

        if schedule:
            from . import fleet_review as review
        else:
            from . import review

        data = self._read_json(2 * MIB if action == "verify-answer" else 16384)
        question = data.get("question")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
            raise ValueError("请输入 1 到 1000 个字符的问题。")
        question = question.strip()
        if not self.server.question_slot.acquire(blocking=False):
            raise _Problem(429, "正在处理另一个本地诊断问题，请稍后重试。")
        try:
            with self._review_source(jid, schedule) as (task, result, historical):
                supplied = data.get("proof")
                if (action == "ask" and "assistant" in data) or (
                    action == "verify-answer" and isinstance(supplied, dict) and supplied.get("schema_version") == 2
                ):
                    from . import inquiry

                    def observe(ops, view):
                        if not self.server.edge_slot.acquire(timeout=READ_WAIT):
                            raise _Problem(429, "设备记录正在更新，请稍后重试。")
                        try:
                            kb = self.server.knowledge
                            if schedule:
                                return review.evidence(task, result, question, ops, kb)
                            return review.evidence(
                                task, result, question, inquiry.projected(ops), kb,
                                historical=historical, inquiry=(ops, view),
                            )
                        finally:
                            self.server.edge_slot.release()

                    if action == "verify-answer":
                        if schedule:
                            raise ValueError("请使用调度问答的证明记录。")
                        proof = observe(supplied.get("operations"), supplied.get("view"))
                        return {
                            "passed": canonical_digest(proof) == canonical_digest(supplied),
                            "context_sha256": proof["context_sha256"],
                            "scope": "evidence_and_calculation",
                        }
                    self.server.learning.pool.release()
                    return inquiry.ask(
                        self.server, jid, question, data["assistant"], observe,
                        schedule=schedule, historical=historical is not None, result=result,
                    )
                if action == "verify-answer":
                    supplied = data.get("proof")
                    if not isinstance(supplied, dict):
                        raise ValueError("需要此前回答的证明记录。")
                    ops = supplied.get("operations")
                else:
                    self.server.learning.pool.release()
                    selection = (
                        review.choose(question, self.server.model)
                        if schedule
                        else review.choose(question, self.server.model, baseline="baseline" in result)
                    )
                    ops = selection.pop("tools")
                if not self.server.edge_slot.acquire(timeout=READ_WAIT):
                    raise _Problem(429, "本次实验正在处理设备记录，请稍后复算。")
                try:
                    extras = {} if schedule else {"historical": historical}
                    proof = review.evidence(task, result, question, ops, self.server.knowledge, **extras)
                finally:
                    self.server.edge_slot.release()
                if action == "verify-answer":
                    return {
                        "passed": canonical_digest(proof) == canonical_digest(supplied),
                        "context_sha256": proof["context_sha256"],
                        "scope": "evidence_and_calculation",
                    }
                return {**selection, "proof": proof}
        finally:
            self.server.question_slot.release()

    def _schedules(self, parts, data=None):
        from . import fleet

        if not self.server.edge_slot.acquire(timeout=READ_WAIT if data is None else 0):
            raise _Problem(429, "正在处理设备记录或下载，请稍后重试。")
        try:
            space = self.server.workspace
            if len(parts) == 1:
                return fleet.catalog(space) if data is None else fleet.create(space, data)
            if data is not None:
                if parts[2] == "purge":
                    return fleet.purge(space, parts[1], data)
                handler = fleet.observe_pairs if parts[2] == "pairs" else fleet.observe
                return handler(space, parts[1], data)
            if len(parts) == 4:
                return fleet.transfer(space, parts[1], parts[3], self._transfer)
            with fleet.opened(space, parts[1]) as (_, view, _):
                return view
        finally:
            self.server.edge_slot.release()

    def _ingest(self, jid):
        from . import fieldwork

        workspace = self.server.workspace
        length = self._content_length(
            ("application/octet-stream",), fieldwork.MAX_HEADER + fieldwork.MAX_BYTES
        )
        if not self.server.ingress.acquire(blocking=False):
            raise _Problem(429, "有文件正在导入，请稍后重试。")
        try:
            with workspace.download(jid) as (task, result), tempfile.TemporaryDirectory(dir=task) as temp:
                folder = Path(temp) / "inputs"
                folder.mkdir()
                cfg = fieldwork.stage(task, result, self.rfile, length, folder)
                if not self.server.edge_slot.acquire(blocking=False):
                    raise _Problem(429, "正在处理设备记录或模型下载，请稍后再提交。")
                try:
                    with workspace.lock:
                        return workspace.jobs.add_field(task.parent.parent, cfg, folder)
                finally:
                    self.server.edge_slot.release()
        finally:
            self.server.ingress.release()

    def _edge(self, jid, data=None):
        from . import edge

        if not self.server.edge_slot.acquire(timeout=READ_WAIT if data is None else 0):
            raise _Problem(429, "正在处理其他设备记录或模型下载，请稍后重试。")
        try:
            with self.server.workspace.download(jid) as (task, result):
                if data is None:
                    return edge.details(task, result)
                return edge.observe(task, result, data)
        finally:
            self.server.edge_slot.release()

    def _download(self, jid, name):
        from . import edge

        if jid == "showcase":
            from . import showcase, summary

            result, _, record = showcase.read()
            if name == "summary.html":
                content = summary.html(record).encode()
            elif name in ("summary.json", "timings.csv", "board-check.json", "readback.json"):
                content = (showcase.CASE / name).read_bytes()
            else:
                content = artifact_path(showcase.CASE, result, name).read_bytes()
            self._transfer(BytesIO(content), "example-" + name)
            return
        if name == "preset.json":
            from .files import state
            from .presets import create

            with self.server.workspace.download(jid) as (task, result):
                content = create(task, result, state(task.parent.parent))
                self._transfer(
                    BytesIO(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2).encode()),
                    "preset-" + jid[:8] + ".json",
                )
            return
        if name in (
            "bundle.zip",
            "candidate.rknn",
            "audit.zip",
            "package.zip",
            "profiles.zip",
            "summary.html",
            "summary.json",
        ):
            if not self.server.edge_slot.acquire(timeout=READ_WAIT):
                raise _Problem(429, "设备复核或文件下载进行中，请稍后重试。")
            try:
                with self.server.workspace.download(jid) as (task, result):
                    if name in ("summary.html", "summary.json"):
                        from .summary import render

                        content = render(task, result, name)
                        self._transfer(BytesIO(content), f"rknn-{jid[:8]}-{name}")
                    elif name in ("audit.zip", "package.zip", "profiles.zip"):
                        with tempfile.TemporaryFile(dir=self.server.workspace.root) as stream:
                            edge.download(task, result, name, stream)
                            self._transfer(stream, name)
                    else:
                        edge.allow_export(task, result)
                        self._export(task, result, jid, name)
            finally:
                self.server.edge_slot.release()
        else:
            with self.server.workspace.download(jid) as (task, result):
                self._export(task, result, jid, name)

    def _export(self, task, result, jid, name):
        workspace = self.server.workspace
        if name == "bundle.zip":
            size = (task.parent.parent / "model.onnx").stat().st_size
            size += sum(item["bytes"] for item in result["files"])
            size += (result["dataset"] or {}).get("bytes", 0)
            space(workspace.root, size + 8 * MIB)
            with tempfile.TemporaryFile(dir=workspace.root) as stream:
                build_bundle(task.parent.parent, task, result, stream)
                self._transfer(stream, f"rknn-{jid[:8]}.zip")
        else:
            with artifact_path(task, result, name).open("rb") as stream:
                self._transfer(stream, name)

    def _transfer(self, stream, name):
        size = stream.seek(0, 2)
        stream.seek(0)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        shutil.copyfileobj(stream, self.wfile, length=MIB)


def create_server(workspace=None, port=0, **options):
    from ..learning.service import Learning
    from .maintenance import Maintenance
    server = lab_server.create_server(port, handler_class=Handler, server_class=StudioServer, **options)
    try:
        server.workspace = Workspace(workspace)
        server.maintenance = Maintenance(server)
        server.learning = Learning(server.workspace)
        server.token = secrets.token_urlsafe(32)
        server.ingress = threading.BoundedSemaphore(3)
        server.doctor = EnvironmentProbe(diagnose)
        server.edge_slot = threading.BoundedSemaphore(1)
    except Exception:
        server.server_close()
        raise
    return server


def serve(args):
    try:
        server = create_server(
            args.workspace,
            args.port,
            model=args.model,
            library=args.library,
            knowledge_dir=args.knowledge_dir,
            probe=args.probe,
        )
    except OSError as exc:
        if exc.errno in (48, 98, 10048):
            raise ValueError(
                "端口已占用。请打开已启动的工作台，或使用 studio --port 0 自动选择空闲端口。"
            ) from exc
        raise
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(
            f"RKNN Bridge {__version__} · 本地工作台\n{url}\n项目目录 {server.workspace.root}\n"
            "只导入有权使用并信任的本地模型。按 Ctrl+C 退出。",
            flush=True,
        )
        if args.open:
            threading.Timer(0.3, webbrowser.open, args=[url]).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("正在关闭工作台并停止未完成的任务。")
