"""Device handoff using the same acceptance, readback and board gates as the CLI.

There is deliberately no remote-login endpoint. Transferring a kit and collecting
the output of the native tools remain explicit, user-controlled operations.
"""

import json
import math
import shutil
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from .. import board, deployment, profiling
from ..fingerprints import file_digest
from ..json_input import parse_json, read_json
from ..recipe import write_json_new
from .bundle import _entry, artifact_path
from .data import checked_set
from .files import MIB, SHA, atomic, local, space, verify_file

MAX_PROBES = 128
MAX_TRANSPORT = 128 * MIB
MAX_REPLAY = 64 * MIB
AUDIT = """RKNN Bridge · 板端端口检查

这是端口回读工具包。仅含选中的模型和审计工具源码，没有训练数据或 SDK。
请使用可信的 RK3588 Linux 环境和本机匹配的 rknn_api.h、librknnrt.so。
依赖 CMake 3.16+、C++17、pkg-config、jsoncpp 和 OpenSSL 开发包。

cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DRKNN_INCLUDE_DIR="$RKNN_INCLUDE_DIR" -DRKNN_LIBRARY="$RKNN_LIBRARY"
cmake --build build --target bridge-audit bridge-runner -j 2
build/bridge-audit recommended.rknn runtime.json

将 runtime.json 带回原任务的板端复核页。未完成端口对账前不生成部署包。
获得部署包后在本目录把它解压到 package 目录，再执行以下命令。

build/bridge-runner run package replay.json

将 replay.json 带回复核。文件名必须是本次新建，已有文件请保留并换用新名称。

数值复核通过后，再下载含 board-check.json 的部署包，解压到 verified 目录。
按需采集独立的运行器时延。多次采集请使用不同的输出文件名。

build/bridge-runner bench verified profile.json
"""


def experiment(task, result):
    if (
        result.get("action") != "tune"
        or result.get("verdict") != "confirmed"
        or not result.get("acceptance_sha256")
    ):
        raise ValueError("需要独立复核通过且具有编译端口记录的搜索任务。")
    root = local(task, "experiment")
    verify_file(local(root, "acceptance.json"), result["acceptance_sha256"])
    study, compiler = deployment.accepted(root)
    verify_file(artifact_path(task, result, "candidate.rknn"), study["artifact_sha256"])
    if file_digest(artifact_path(task, result, "study.json")) != file_digest(root / "study.json"):
        raise ValueError("任务产物与独立验收记录不一致。")
    return root, study, compiler


def blocked(root):
    if board.board_blocked(root) or (root / "field-block.json").exists():
        return True
    path = local(root, "readback.json", exists=False)
    if field_blocked(root):
        return True
    if path.exists():
        study, compiler = deployment.accepted(root)
        deployment.verified_readback(root, study, compiler)
    return False


def field_blocked(root):
    # The worker may have been stopped between publishing a batch and its veto marker.
    if (root / "field-block.json").exists():
        return True
    if local(root, "field-batches", exists=False).exists():
        from .fieldwork import history

        study, _ = deployment.accepted(root)
        return any(not row["passed"] for row in history(root, study))
    return False


def allow_export(task, result):
    if result.get("acceptance_sha256"):
        root, study, compiler = experiment(task, result)
        if blocked(root):
            raise ValueError("现场或板端复核未通过，已停止导出这份候选。")
        if local(task, "package", exists=False).exists():
            _package(task, root, study, compiler)


def _current(root, study, compiler):
    path = local(root, "readback.json", exists=False)
    if not path.exists():
        return None
    recorded = read_json(path)
    value = deployment.reconcile(compiler, recorded["runtime"], study["artifact_sha256"])
    if value != recorded:
        raise ValueError("板端端口回读记录已变化，请重新导入运行时报告。")
    return value


def _package(task, root, study, compiler, *, diagnostic=False):
    deployment.verified_readback(root, study, compiler)
    package = local(task, "package")
    if file_digest(local(package, "acceptance.json")) != file_digest(root / "acceptance.json"):
        raise ValueError("部署包和本次验收戳不一致。")
    if read_json(local(package, "readback.json")) != read_json(local(root, "readback.json")):
        raise ValueError("部署包与当前回读不一致。请恢复本次装配的设备记录。")
    stamp = deployment.verify_package(package, diagnostic=diagnostic)
    return package, stamp


def _logs(task):
    folder = local(task, "profiles", exists=False)
    index = local(folder, "index.json", exists=False)
    if not index.exists():
        return []
    ids = read_json(index)
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= profiling.MAX_RUNS
        or any(not isinstance(i, str) or not SHA.fullmatch(i) for i in ids)
    ):
        raise ValueError("板端计时索引异常。")
    return [profiling.read_log(verify_file(local(folder, i + ".json"), i)) for i in ids]


def _append_profile(task, package, raw):
    if not isinstance(raw, bytes):
        raise ValueError("请直接导入 bridge-runner bench 生成的原始 JSON 文件。")
    logs = _logs(task)
    result = profiling.summarize(package, logs + [raw])
    folder = local(task, "profiles", exists=False)
    folder.mkdir(exist_ok=True)
    sha = result["runs"][-1]["sha256"]
    file = local(folder, sha + ".json", exists=False)
    if file.exists():
        verify_file(file, sha)
    else:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / "profile.json"
            path.write_bytes(raw)
            path.replace(file)
    atomic(folder / "index.json", [run["sha256"] for run in result["runs"]])


def details(task, result):
    from .fieldwork import history

    root, study, compiler = experiment(task, result)
    runtime = _current(root, study, compiler)
    batches = history(root, study)
    rejected = (root / "field-block.json").exists() or any(not item["passed"] for item in batches)
    board_failed = board.board_blocked(root)
    blocked_now = board_failed or rejected
    n = study["splits"]["holdout"]["rows"]
    per_sample = sum(4 * math.prod(port["shape"]) for port in compiler["inputs"])
    # Estimate the JSON budget before sealing the sample IDs. Large maps are
    # encoded as float32 bytes, small vectors as decimal JSON with indentation.
    sizes = [math.prod(port["shape"]) for port in compiler["ports"]["outputs"]]
    packed = sum(4 * n for n in sizes if n > 1024)
    encoded = 2048 + sum(1024 + (40 * n if n <= 1024 else 4 * ((4 * n + 2) // 3)) for n in sizes)
    capacity = min(
        MAX_TRANSPORT // max(1, per_sample),
        board.MAX_PACKED_OUTPUT // max(1, packed),
        (MAX_REPLAY - MIB) // encoded,
    )
    state = {
        "artifact_sha256": study["artifact_sha256"],
        "holdout": n,
        "ports": compiler["ports"],
        "source": compiler["inputs"],
        "ort": _has_ort(),
        "target": compiler["target"],
        "runtime": runtime,
        "blocked": blocked_now,
        "field": batches,
        "board_failed": board_failed,
        "field_failed": rejected,
        "max_samples": min(MAX_PROBES, n, capacity),
        "packed_per_sample": packed,
        "package": None,
    }
    if local(task, "package", exists=False).exists() and runtime and runtime["passed"]:
        package, stamp = _package(task, root, study, compiler, diagnostic=True)
        state["package"] = {
            "samples": [s["sample"] for s in read_json(package / "contract.json")["samples"]],
            "stamp_sha256": file_digest(package / "stamp.json"),
            "report_sha256": stamp["report_sha256"],
            "check": board.local_check(package, study),
        }
        if not blocked_now and state["package"]["check"] and state["package"]["check"]["passed"]:
            try:
                if logs := _logs(task):
                    state["profile"] = profiling.summarize(package, logs, include_times=True)
            except (OSError, ValueError, KeyError, TypeError):
                # Timing is optional. Never show partial numbers from a damaged batch.
                state["profile_issue"] = "计时日志或索引无法核对，已隐藏全部时延数据。请从备份恢复。"
    return state


def _ship(task, result, root, study, compiler, data):
    ids = data.get("samples")
    status = details(task, result)
    if not status["runtime"] or not status["runtime"]["passed"]:
        raise ValueError("装配前请导入本次模型的 runtime.json，确认设备端口与编译记录一致。")
    max_items = status["max_samples"]
    if max_items < 1:
        raise ValueError("单样本输入或输出过大。请缩小输入尺寸或改用更小的输出图。")
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= max_items
        or any(type(v) is not int or not 1 <= v <= study["splits"]["holdout"]["rows"] for v in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError(f"请提供 1 到 {max_items} 个不重复的留出样本编号，从 1 开始。")
    deployment.verified_readback(root, study, compiler)
    destination = local(task, "package", exists=False)
    if destination.exists():
        raise ValueError("本任务已经装配。请使用现有包以保持设备验证记录一致。")
    dataset = result["dataset"]
    folder, _ = checked_set(task.parent.parent, dataset["key"], dataset["sha256"])
    verify_file(local(task.parent.parent, "model.onnx"), result["model_sha256"])
    space(task, dataset["bytes"] + (root / "recommended.rknn").stat().st_size + MAX_TRANSPORT)
    with tempfile.TemporaryDirectory(dir=task) as tmp:
        labels = None
        if data.get("labels") is not None:
            labels = write_json_new(Path(tmp) / "labels.json", data["labels"])
        deployment.ship(root, destination, holdout=folder / "holdout.txt", samples=ids, labels=labels)


def observe(task, result, data):
    root, study, compiler = experiment(task, result)
    action = data.get("action")
    if board.board_blocked(root) or field_blocked(root):
        raise ValueError("此方案已有实测拒绝记录。请修正后使用独立数据重新验收。")
    if action == "ship":
        _ship(task, result, root, study, compiler, data)
    elif action == "profile":
        package, _ = _package(task, root, study, compiler)
        _append_profile(task, package, data.get("raw"))
    elif action in ("readback", "check"):
        raw = data.get("raw")
        record = parse_json(raw.decode("utf-8-sig")) if isinstance(raw, bytes) else data.get("record")
        if not isinstance(record, dict):
            raise ValueError("请选择 C++ 运行器生成的 JSON 文件。")
        json.dumps(record, allow_nan=False, ensure_ascii=False).encode()
        with tempfile.TemporaryDirectory(dir=task) as tmp:
            source = Path(tmp) / "runtime.json"
            if isinstance(raw, bytes):
                source.write_bytes(raw)
            else:
                write_json_new(source, record)
            if action == "readback":
                fresh = deployment.reconcile(compiler, record, study["artifact_sha256"])
                for key in ("api", "driver", "artifact_sha256"):
                    if not isinstance(record[key], str) or not 1 <= len(record[key].strip()) <= 256:
                        raise ValueError("不支持的设备运行库或驱动标识。")
                for port in record["inputs"] + record["outputs"]:
                    dims = port.get("shape")
                    if (
                        not isinstance(dims, list)
                        or not 1 <= len(dims) <= 32
                        or not all(type(n) is int and n > 0 for n in dims)
                        or not all(isinstance(port.get(k), str) for k in ("name", "layout", "dtype"))
                    ):
                        raise ValueError("设备端口缺少合法的形状、名称、布局或类型。")
                previous = local(task, "package", "readback.json", exists=False)
                if fresh["passed"] and previous.exists() and fresh != read_json(previous):
                    raise ValueError("已装配其他运行时版本。为保留原始验收记录，请为新设备重新发起任务。")
                deployment.readback(root, source)
            else:
                if not _has_ort():
                    raise ValueError("板端数值复核需要安装 onnxruntime。")
                package, _ = _package(task, root, study, compiler)
                reference = verify_file(local(task.parent.parent, "model.onnx"), result["model_sha256"])
                output = local(package, "board-check.json", exists=False)
                if output.exists():
                    raise ValueError("本次部署包已经复核。请使用新的验收任务进行再次验证。")
                board.check_device(package, source, reference, output=output, experiment=root)
    else:
        raise ValueError("未识别的板端复核操作。")
    return details(task, result)


def _has_ort():
    import importlib.util

    return importlib.util.find_spec("onnxruntime") is not None


def download(task, result, name, stream):
    root, study, compiler = experiment(task, result)
    if board.board_blocked(root) or field_blocked(root):
        raise ValueError("复核被拒绝，不允许导出。")
    if name == "audit.zip":
        files = {"recommended.rknn": root / "recommended.rknn", "README.txt": AUDIT.encode()}
        files.update({"native/" + f: deployment.NATIVE / f for f in (*deployment.SOURCES, "audit.cpp")})
    elif name == "package.zip":
        package, stamp = _package(task, root, study, compiler)
        files = {f: local(package, f) for f in (*stamp["files"], "stamp.json")}
        if board.local_check(package, study):
            files["board-check.json"] = local(package, "board-check.json")
    elif name == "profiles.zip":
        package, _ = _package(task, root, study, compiler)
        logs = _logs(task)
        summary = profiling.summarize(package, logs)
        files = {f"profile-{i:02}.json": raw for i, raw in enumerate(logs, 1)}
        files["summary.json"] = json.dumps(summary, indent=2, allow_nan=False).encode()
    else:
        raise FileNotFoundError
    space(task, sum(x.stat().st_size for x in files.values() if isinstance(x, Path)) + 8 * MIB)
    with ZipFile(stream, "w") as zipfile:
        for filename, path in sorted(files.items()):
            with (
                BytesIO(path) if isinstance(path, bytes) else path.open("rb") as src,
                zipfile.open(_entry(filename), "w") as dst,
            ):
                shutil.copyfileobj(src, dst, length=MIB)
