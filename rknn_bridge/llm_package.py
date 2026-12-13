"""Make a portable, PC-accepted RKLLM directory. No base weights or evaluation text."""

import re
import shutil
from pathlib import Path

from . import llm_audit, llm_study
from .deployment import NATIVE, _hashes, directory
from .json_input import canonical_digest, read_json
from .recipe import write_json_new
from .studio.files import local

SOURCES = ("CMakeLists.txt", "common.hpp", "text.cpp")
FILES = ("rkllm.json", "plan.json", "model.rkllm", "recipe.json", *SOURCES)
DRIVER = (0, 9, 7)


def _trial(report, trial):
    result = next((x for x in report["trials"] if x["id"] == trial), None)
    if not result or not result["passed"] or trial not in report["accepted"]:
        raise ValueError("只能装配通过原始独立留出门槛的 RKLLM 配方。")
    return result


def _manifest(root, trial):
    raw = read_json(local(root, "rkllm.json"))
    report = llm_study.validate_record(raw)
    plan = read_json(local(root, "plan.json"))
    llm_audit.check_plan(report, plan)
    selected = _trial(report, trial)
    recipe = read_json(local(root, "recipe.json"))
    if canonical_digest(recipe) != canonical_digest(selected["recipe"]):
        raise ValueError("装配的配方与验收版本不一致。")
    hashes = _hashes(root, FILES)
    if hashes["model.rkllm"] != selected["artifact_sha256"]:
        raise ValueError("实际 RKLLM 二进制与通过验收的候选不一致。")
    return {
        "kind": "rkllm_package",
        "schema_version": 1,
        "status": "pc_accepted",
        "trial": trial,
        "version": llm_study.VERSION,
        "target": recipe["target"],
        "driver_min": ".".join(map(str, DRIVER)),
        "report_sha256": canonical_digest(raw),
        "plan_sha256": canonical_digest(plan),
        "files": hashes,
    }


def ship(path, output, *, trial, calibration, holdout, model, reference=None):
    source = Path(path).resolve(strict=True)
    root = source.parent
    record = llm_study.validate_record(read_json(source))
    selected = _trial(record, trial)
    checked = llm_audit.audit(
        source, calibration=calibration, holdout=holdout, model=model, reference=reference, artifacts=root
    )
    if not all(checked[k] for k in ("passed", "model_verified", "artifacts_verified")):
        raise ValueError("RKLLM 装配缺少完整的审计证据。")
    with directory(output) as stage:
        shutil.copyfile(source, stage / "rkllm.json")
        shutil.copyfile(root / "plan.json", stage / "plan.json")
        shutil.copyfile(root / trial / "model.rkllm", stage / "model.rkllm")
        write_json_new(stage / "recipe.json", selected["recipe"])
        for name in SOURCES:
            shutil.copyfile(NATIVE / name, stage / name)
        manifest = _manifest(stage, trial)
        if any(manifest[k] != checked[k] for k in ("report_sha256", "plan_sha256")):
            raise ValueError("装配过程中验收记录发生变化。")
        write_json_new(stage / "stamp.json", manifest)
    return Path(output) / "stamp.json"


def verify(package, *, driver=None):
    root = Path(package)
    stamp = read_json(local(root, "stamp.json"))
    if not isinstance(stamp, dict) or canonical_digest(
        _manifest(root, stamp.get("trial"))
    ) != canonical_digest(stamp):
        raise ValueError("RKLLM 包的验收戳、配方或文件指纹不一致。")
    result = {
        "kind": "rkllm_package_check",
        "passed": True,
        "package": stamp,
        "driver_check": "not_checked",
    }
    if driver is not None:
        if not isinstance(driver, str) or not re.fullmatch(r"[0-9]{1,5}\.[0-9]{1,5}\.[0-9]{1,5}", driver):
            raise ValueError("驱动版本应为三段非负整数。")
        eligible = tuple(map(int, driver.split("."))) >= DRIVER
        result.update(
            driver=driver, driver_check="compatible_version" if eligible else "blocked", passed=eligible
        )
    return result
