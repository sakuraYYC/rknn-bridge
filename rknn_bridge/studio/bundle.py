"""Portable conversion inputs and immutable results, independent of the local workspace."""

import hashlib
import json
import re
import shutil
import zlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

from .. import __version__
from ..deployment import directory
from ..fingerprints import file_digest
from ..json_input import parse_json
from ..recipe import _validate as validate_recipe
from .data import checked_set
from .files import MAX_MODEL, MAX_TENSORS, MIB, SHA, local, space, verify_file

EXPORTS = {
    "recipe.json",
    "plan.json",
    "report.json",
    "validation.json",
    "holdout.json",
    "study.json",
    "candidate.rknn",
    "layers.json",
    "candidate-top2.csv",
    "recommended.json",
    "patch.json",
    "adapted.onnx",
    "checks.json",
    "settings.json",
    "original.onnx",
    "baseline.json",
}
DATA_NAMES = re.compile(
    r"data/(?:[0-9]{6}\.npy|(?:calibration|validation|holdout)\.txt|"
    r"(?:validation-labels|holdout-labels|preprocess|samples|dataset)\.json)"
)
MANIFEST = "bundle.json"
MAX_TOTAL = MAX_TENSORS + 4 * MAX_MODEL + 128 * MIB
KIND = "rknn-bridge-reproduction"
VERDICTS = {
    "plan": ("planned",),
    "baseline": ("baselined",),
    "layers": ("listed",),
    "convert": ("compiled",),
    "evaluate": ("validation_only", "measured", "rejected"),
    "tune": ("confirmed", "rejected", "no_match"),
}


def artifacts(folder):
    items = []
    for name in sorted(EXPORTS):
        path = local(folder, name, exists=False)
        if path.is_file():
            items.append({"name": name, "bytes": path.stat().st_size, "sha256": file_digest(path)})
    return items


def artifact_path(job, result, name):
    item = next((item for item in result["files"] if item["name"] == name), None)
    if not item or name not in EXPORTS:
        raise FileNotFoundError("本次任务没有该文件。")
    return verify_file(local(job, "exports", name), item["sha256"])


def _entry(name):
    entry = ZipInfo(name)
    entry.compress_type = ZIP_DEFLATED
    entry.create_system = 3
    entry.external_attr = 0o100600 << 16
    return entry


def _guide(result):
    text = [
        "RKNN Bridge " + __version__,
        "",
        "本包用于复现实验。内含模型和可能敏感的预处理张量，请勿公开转发。",
        "bundle.json 记录文件摘要，仅用于核对内容一致性。编译或模拟器通过不代表板端验收。",
        "在解压前用 python -m rknn_bridge verify-bundle <ZIP> 校验，在空目录解压后运行以下命令。",
        "",
        "python -m rknn_bridge doctor --require-sdk " + result["plan"]["target"],
        "python -m rknn_bridge replay recipe.json -o replay.rknn",
    ]
    if "study.json" in {item["name"] for item in result["files"]}:
        text += [
            "",
            "recipe.json 是搜索起点。可复核已测结果，搜索设置见 settings.json。",
            "python -m rknn_bridge review-study study.json --require-confirmed",
        ]
        if result["verdict"] == "confirmed":
            text.append("python -m rknn_bridge replay recommended.json -o candidate-replay.rknn")
    if result["action"] == "baseline":
        text += [
            "",
            "baseline.json 仅为原始 ONNX 的 CPU 验证集试跑。上述 replay 会调用 SDK 编译，未在试跑时执行。",
        ]
    if result.get("dataset"):
        text += ["", "data/samples.json 对应输入指纹和分组信息。data/*.npy 已按输入约定预处理。"]
    return ("\n".join(text) + "\n").encode()


def build_bundle(project, job, result, stream):
    """Write an allowlisted archive. Never walk an upload, run output or user directory."""
    files = {"model.onnx": verify_file(local(project, "model.onnx"), result["model_sha256"])}
    expected = {"model.onnx": result["model_sha256"]}
    for item in result["files"]:
        name = item["name"]
        files[name] = artifact_path(job, result, name)
        expected[name] = item["sha256"]
    dataset = result.get("dataset")
    if dataset:
        root, info = checked_set(project, dataset["key"], dataset["sha256"])
        for name in [*info["files"], "dataset.json"]:
            if not DATA_NAMES.fullmatch("data/" + name):
                raise ValueError("不支持的数据集成员。")
            files["data/" + name] = local(root, name)
            expected["data/" + name] = (
                dataset["sha256"] if name == "dataset.json" else info["files"][name]
            )
    metadata = {
        "kind": KIND,
        "schema_version": 1,
        "version": result["version"],
        "operation": result["action"],
        "verdict": result["verdict"],
        "model_sha256": result["model_sha256"],
        "files": {},
    }
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for name in sorted([*files, "README.txt"]):
            sha = hashlib.sha256()
            size = 0
            with (
                files[name].open("rb") if name in files else BytesIO(_guide(result)) as src,
                archive.open(_entry(name), "w") as dest,
            ):
                for block in iter(lambda: src.read(MIB), b""):
                    dest.write(block)
                    size += len(block)
                    sha.update(block)
            if name in expected and expected[name] != sha.hexdigest():
                raise ValueError("打包过程中检测到文件变化，请检查任务记录。")
            metadata["files"][name] = {"bytes": size, "sha256": sha.hexdigest()}
        archive.writestr(
            _entry(MANIFEST), json.dumps(metadata, indent=2, sort_keys=True).encode() + b"\n"
        )
    return metadata


def _contracts(archive, names, data):
    from ..graph_patch import verify_patch_record
    from ..study import decide, validate_study

    def record(name):
        content = parse_json(archive.read(name).decode("utf8"))
        if not isinstance(content, dict):
            raise ValueError("复现包记录需要 JSON 对象。")
        return content

    operation = data.get("operation")
    verdict = data.get("verdict")
    files = data["files"]
    if (
        not isinstance(operation, str)
        or verdict not in VERDICTS.get(operation, ())
        or ("candidate.rknn" in names)
        != (verdict in ("compiled", "measured", "validation_only", "confirmed"))
        or ("recommended.json" in names) != (verdict == "confirmed")
        or ("study.json" in names) != (operation == "tune")
        or ("baseline.json" in names) != (operation == "baseline")
    ):
        raise ValueError("复现包的任务、结论与模型文件不一致。")
    plan, config = record("plan.json"), record("settings.json")
    if (
        plan.get("model") != "model.onnx"
        or plan["target"] != config["target"]
        or plan["quant_mode"] != ("ptq" if operation == "layers" else config["mode"])
    ):
        raise ValueError("复现包的模型、芯片或量化设置不一致。")
    patch_members = {"original.onnx", "adapted.onnx", "patch.json"}
    if names & patch_members and (operation != "tune" or not patch_members <= names):
        raise ValueError("图适配产物不完整或与操作不符。")
    if operation == "tune":
        study = validate_study(record("study.json"))
        model = "adapted.onnx" if "patch.json" in names else "model.onnx"
        if (
            study["model_sha256"] != files[model]["sha256"]
            or study["target"] != plan["target"]
            or study["sdk_version"] != plan["version"]
            or study.get("patch_sha256") != files.get("patch.json", {}).get("sha256")
            or study.get("artifact_sha256") != files.get("candidate.rknn", {}).get("sha256")
            or study["budget"] != config["budget"]
            or decide(study)["status"] != verdict
        ):
            raise ValueError("搜索表与复现包的结论或产物指纹不一致。")
        if "patch.json" in names:
            patch = record("patch.json")
            verify_patch_record(patch, study["target"], study["sdk_version"], study["model_sha256"])
            if (
                patch["original_sha256"] != data["model_sha256"]
                or files["original.onnx"]["sha256"] != data["model_sha256"]
                or patch["proof"]["tensors_sha256"] != study["splits"]["validation"]["sha256"]
                or patch["proof"]["rows"] != study["splits"]["validation"]["rows"]
            ):
                raise ValueError("图适配与原图或验证数据不匹配。")
        if study["confirmation"]:
            for part in ("validation", "holdout"):
                report = record(part + ".json")
                if (
                    report["model_sha256"] != study["model_sha256"]
                    or report["validation_tensors_sha256"] != study["splits"][part]["sha256"]
                    or {v["name"]: v["rmse"] for v in report["candidate"]["outputs"]}
                    != study["confirmation"][part]
                ):
                    raise ValueError("复核报告与搜索表不一致。")
    if operation == "evaluate":
        report = record("report.json")
        if (
            report["model_sha256"] != data["model_sha256"]
            or record("checks.json")["passed"] is not (verdict != "rejected")
            or verdict != "rejected"
            and report["candidate"]["artifact_sha256"] != files["candidate.rknn"]["sha256"]
        ):
            raise ValueError("评估结果与复现包的模型或结论不一致。")
    for member in ("recipe.json", "recommended.json"):
        if member not in names:
            continue
        recipe = record(member)
        validate_recipe(recipe)
        model = "adapted.onnx" if "patch.json" in names and member == "recommended.json" else "model.onnx"
        if (
            recipe.get("model") != model
            or model not in names
            or recipe["target"] != plan["target"]
            or recipe.get("dataset")
            != ("data/calibration.txt" if "data/calibration.txt" in names else None)
        ):
            raise ValueError("配方需要引用包内模型和校准清单。")
    payload = {n for n in names if n.startswith("data/")}
    if operation == "baseline":
        from .baseline import verify

        if not {"data/dataset.json", "data/validation.txt", "data/samples.json"} <= payload:
            raise ValueError("浮点试跑缺少验证集。")
        split = record("data/dataset.json")["summary"]["splits"]["validation"]
        verify(record("baseline.json"), data["model_sha256"], plan, config, split)
    if not payload:
        return
    if not {"data/dataset.json", "data/samples.json"} <= payload:
        raise ValueError("复现包缺少张量索引。")
    dataset = parse_json(archive.read("data/dataset.json").decode("utf8"))
    digests = {n[5:]: data["files"][n]["sha256"] for n in payload if n != "data/dataset.json"}
    if not isinstance(dataset, dict) or dataset.get("files") != digests:
        raise ValueError("张量索引与文件清单不一致。")
    used = set()
    for member in sorted(payload):
        if member.endswith(".txt"):
            rows = archive.read(member).decode("utf8").splitlines()
            if (
                not rows
                or any(not re.fullmatch(r"[0-9]{6}\.npy", row) for row in rows)
                or len(set(rows)) != len(rows)
                or used.intersection(rows)
            ):
                raise ValueError("清单必须仅含互不重复的包内张量文件名。")
            used.update(rows)
    if used != {key for key in digests if key.endswith(".npy")}:
        raise ValueError("数据清单与张量文件不一致。")


def _check(archive):
    items = archive.infolist()
    names = {i.filename for i in items}
    if (
        len(names) != len(items)
        or len(items) > 2200
        or not {"model.onnx", "recipe.json", "settings.json", "plan.json", MANIFEST} <= names
        or sum(i.file_size for i in items) > MAX_TOTAL
        or archive.getinfo(MANIFEST).file_size > MIB
    ):
        raise ValueError("文件清单不完整、包含重复项或超过复现包大小限制。")
    for item in items:
        name = item.filename
        if (
            name not in EXPORTS | {"model.onnx", MANIFEST, "README.txt"}
            and not DATA_NAMES.fullmatch(name)
            or item.orig_filename != name
            or item.file_size <= 0
            or name.endswith((".json", ".txt"))
            and item.file_size > 32 * MIB
            or item.compress_type not in (0, ZIP_DEFLATED)
            or item.external_attr >> 28 not in (0, 8)
            or item.flag_bits & 1
        ):
            raise ValueError("复现包只能包含规定的普通文件。")
    data = parse_json(archive.read(MANIFEST).decode("utf8"))
    if (
        not isinstance(data, dict)
        or data.get("kind") != KIND
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
        or not isinstance(data.get("files"), dict)
        or set(data["files"]) != names - {MANIFEST}
    ):
        raise ValueError("复现包格式或文件清单不一致。")
    for name, item in data["files"].items():
        if (
            not isinstance(item, dict)
            or type(item.get("bytes")) is not int
            or item["bytes"] != archive.getinfo(name).file_size
        ):
            raise ValueError(f"{name} 文件大小不一致。")
        sha = hashlib.sha256()
        with archive.open(name) as src:
            for block in iter(lambda: src.read(MIB), b""):
                sha.update(block)
        if item.get("sha256") != sha.hexdigest():
            raise ValueError(f"{name} 文件 SHA-256 不一致。")
    if data.get("model_sha256") != data["files"]["model.onnx"]["sha256"]:
        raise ValueError("模型指纹与复现清单不一致。")
    _contracts(archive, names, data)
    return data


def verify_bundle(path, expected=None, *, extract=None):
    path = Path(path)
    try:
        with path.open("rb") as stream:
            sha = hashlib.sha256()
            for block in iter(lambda: stream.read(MIB), b""):
                sha.update(block)
            digest = sha.hexdigest()
            if expected is not None and (
                not SHA.fullmatch(expected.lower()) or digest != expected.lower()
            ):
                raise ValueError("ZIP 整体 SHA-256 与指定值不一致。")
            with ZipFile(stream) as archive:
                data = _check(archive)
                if extract is not None:
                    with directory(extract) as folder:
                        space(folder, sum(item.file_size for item in archive.infolist()))
                        for name in archive.namelist():
                            target = folder / name
                            target.parent.mkdir(exist_ok=True)
                            with archive.open(name) as source, target.open("xb") as dest:
                                shutil.copyfileobj(source, dest, MIB)
                            if name != MANIFEST:
                                verify_file(target, data["files"][name]["sha256"])
    except (
        BadZipFile,
        UnicodeError,
        NotImplementedError,
        EOFError,
        zlib.error,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        AttributeError,
        RecursionError,
    ) as exc:
        raise ValueError("无法读取此复现包，请重新下载并核对 SHA-256。") from exc
    return {
        "passed": True,
        "kind": KIND,
        "sha256": digest,
        "external_hash_verified": expected is not None,
        "files": len(data["files"]),
        "model_sha256": data["model_sha256"],
        "scope": "file_integrity",
        "operation": data["operation"],
        "verdict": data["verdict"],
        "extracted": extract is not None,
    }
