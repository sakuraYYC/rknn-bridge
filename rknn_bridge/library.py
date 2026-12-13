"""Read-only experiment library. HTTP clients select opaque IDs, never filesystem paths."""

import os
from pathlib import Path

from .attribution import validate_attribution
from .board import board_blocked, classification_panel, local_check, validate_comparison
from .deployment import accepted, verify_package
from .fingerprints import file_digest
from .json_input import MAX_LIBRARY_RECORD, canonical_digest, read_json
from .lab_report import summarize_report
from .llm_audit import COMPARISON, check_plan, confirmation, replay_comparison, sensitivity
from .llm_study import board_stats, replay_limits, validate_record
from .record_tools import TOOLS, prompt_for, render
from .scheduling import compare_schedules, summarize_schedule
from .study import decide, validate_study

CATALOG = Path(__file__).with_name("lab_records.json")


def classification(summary):
    return {"classes": summary["classes"], "observed": [v["label"] for v in summary["per_class"]],
            "new_errors": summary["new_errors"]}


def report_record(summary, output=None):
    """Give an uploaded report the same local evidence and replay path as the CLI."""
    facts = {}
    names = [row["name"] for row in summary["outputs"]]
    if output is not None and output not in names:
        raise ValueError("指定的输出不在评估报告中。")
    if "drift" in summary:
        from .drift import STAGES
        drift = summary["drift"].copy()
        if output is not None and len(names) > 1:
            index = names.index(output)
            for key in (*STAGES, "preflight"):
                drift[key] = [drift[key][index]]
        facts["drift"] = ("report.json", drift)
    if "classification" in summary:
        facts["new_errors"] = ("report.json", classification(summary["classification"]))
    return make_record("evaluation", "本次评估", facts)


def make_record(identifier, title, data):
    facts, sources = {}, {}
    for op, (name, fact) in data.items():
        if op not in TOOLS:
            raise ValueError("无效的记录类型。")
        facts[op] = fact
        sources[op] = name
    if "delivery" not in facts:
        facts["delivery"] = {"verified": False}
        sources["delivery"] = "stamp.json（未核验）"
    return {"id": identifier, "title": title, "facts": facts, "sources": sources}


def describe(record):
    panels = []
    for key, fact in record["facts"].items():
        text, items = render(key, fact)
        panels.append({"operation": key, "name": TOOLS[key][0], "prompt": prompt_for(key, fact),
                       "source": record["sources"][key], "digest": canonical_digest(fact),
                       "summary": text, "items": items[:64]})
        if key == "schedule":
            panels[-1]["jobs"] = [{k: j[k] for k in ("package", "mask", "budget_ms", "timings")}
                                  for j in fact["jobs"]]
        if key == "schedule_pairs":
            panels[-1]["comparison"] = {"rounds": fact["rounds"], "jobs": fact["jobs"]}
        if key == "softsign":
            panels[-1]["score_bins"] = [r for r in fact["bins"] if r["count"]]
        if key == "board_cases" and "metrics" in fact:
            panels[-1]["sample_range"] = classification_panel(fact)
        if key == "rkllm":
            panels[-1]["language"] = {
                "samples": fact["datasets"]["holdout"]["samples"],
                "trial_count": len(fact["trials"]),
                "trials": sensitivity(fact, show=128, limit=16),
                "pooled": fact.get("pooled_preview"),
                "comparison_invalid": fact.get("comparison_invalid", False),
            }
    return {"id": record["id"], "title": record["title"], "panels": panels}


def _safe(root, filename):
    path = root / filename
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_LIBRARY_RECORD:
        raise ValueError("记录缺失、过大或为符号链接。")
    return read_json(path)


def _experiment(root, *, scope=None):
    files = {p.name for p in root.iterdir() if p.is_file() and not p.is_symlink()}
    data = {}
    if "study.json" in files:
        study = validate_study(_safe(root, "study.json"))
        for f in ("attribution.json", "attribute.json"):
            if f in files:
                data["attribution"] = (f, validate_attribution(_safe(root, f), study))
        if "patch_sha256" in study:
            from .graph_patch import study_patch
            patch = study_patch(root, study)
            choice = decide(study)
            patch["search"] = {"status": choice["status"], "selected": choice["selected"],
                               "attempted": len(study["trials"]), "study_sha256": canonical_digest(study),
                               "holdout": (study.get("confirmation") or {}).get("holdout")}
            data["patch"] = ("patch.json + study.json", patch)
        if "split.json" in files:
            split = _safe(root, "split.json")
            if split["model_sha256"] != study["model_sha256"] or split["end_to_end"] != study["confirmation"]:
                raise ValueError("切点复核记录不一致。")
            data["partition"] = ("split.json", split)
        if "readback.json" in files:
            from .deployment import reconcile
            runtime = _safe(root, "readback.json")["runtime"]
            data["readback"] = ("readback.json", reconcile(_safe(root, "compiler.json"), runtime,
                                                          study["artifact_sha256"]))
        if "stamp.json" in files:
            stamp = verify_package(root, diagnostic=True)
            check = local_check(root, study)
            blocked = bool(check and not check["passed"])
            source = "board-block.json" if board_blocked(root) else "board-check.json"
            data["delivery"] = ("stamp.json + " + source if blocked else "stamp.json", {
                "verified": not blocked, "board_failed": blocked, "report_sha256": stamp["report_sha256"]})
            if check:
                data["board_check"] = (source, check)
        elif board_blocked(root):
            accepted(root)
            check = local_check(root, study)
            data["delivery"] = ("board-block.json", {"verified": False, "board_failed": True})
            data["board_check"] = ("board-block.json", check)
        if "holdout.json" in files:
            raw = _safe(root, "holdout.json")
            if raw.get("classification") and raw.get("model_sha256") == study["model_sha256"]:
                stats = classification(summarize_report(raw)["classification"])
                stats["max_new_errors"] = study.get("max_new_errors", 0)
                data["new_errors"] = ("holdout.json", stats)
    elif "patch.json" in files:
        # Only inspect known siblings. Never follow paths in a user-supplied recipe when indexing.
        if root.name.endswith(".adapt") and (root.with_suffix("") / "study.json").exists():
            return {}
        patch = _safe(root, "patch.json")
        from .graph_patch import verify_patch_record
        if (not {"original.onnx", "adapted.onnx"}.issubset(files)
                or file_digest(root / "original.onnx") != patch["original_sha256"]
                or file_digest(root / "adapted.onnx") != patch["model_sha256"]):
            raise ValueError("独立补丁与当前模型或数值证明不匹配。")
        verify_patch_record(patch, patch["target"], patch["version"], patch["model_sha256"])
        patch.pop("search", None)
        data["patch"] = ("patch.json", patch)
    elif "batch.json" in files:
        from .field import validate_batch, validate_continuation
        batch = _safe(root, "batch.json")
        report = _safe(root, "report.json")
        if file_digest(root / "report.json") != batch["report_sha256"]:
            raise ValueError("回灌批次指纹或指标不一致。")
        validate_batch(batch, report)
        if "continuation.json" in files:
            history = _safe(root, "continuation.json")
            validate_continuation(batch, history)
            parent = root.parent.parent
            if (scope and root.parent.name == "field-batches" and parent.resolve().is_relative_to(scope)
                    and (parent / "study.json").is_file()):
                from .field import recover_trials
                recover_trials(parent, validate_study(_safe(parent, "study.json")))
            batch["continuation"] = history
        data["ingest"] = ("batch.json", batch)
    elif "rkllm.json" in files:
        raw = _safe(root, "rkllm.json")
        record = validate_record(raw)
        if "plan.json" in files:
            check_plan(record, _safe(root, "plan.json"))
        record.pop("pooled_preview", None)
        record.pop("comparison_invalid", None)
        source = "rkllm.json"
        if os.path.lexists(root / COMPARISON):
            try:
                record["pooled_preview"] = replay_comparison(record, _safe(root, COMPARISON), canonical_digest(raw))
                source += " + " + COMPARISON
            except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
                record["comparison_invalid"] = True
        record.pop("board", None)
        record.pop("preview", None)
        if "preview.json" in files:
            limits = _safe(root, "preview.json")["limits"]
            record["preview"] = replay_limits(root / "rkllm.json", max_ppl=limits["max_perplexity"],
                                               min_agreement=limits["min_token_agreement"])
        if {"runtime.json", "runtime.log"} <= files and not (root / "runtime.log").is_symlink():
            runtime = _safe(root, "runtime.json")
            ident = next(t["id"] for t in record["trials"] if t["artifact_sha256"] == runtime["artifact_sha256"])
            record["board"] = board_stats(root / "rkllm.json", ident, root / "runtime.json", root / "runtime.log")
        data["rkllm"] = (source, record)
    elif "schedule.json" in files:
        if "schedule-run.json" in files:
            data["schedule"] = ("schedule-run.json", summarize_schedule(root / "schedule.json", root / "schedule-run.json"))
        if "same.json" in files and (root / "pairs").exists():
            data["schedule_pairs"] = ("same.json + schedule.json + pairs/index.json", compare_schedules(root))
    elif "report.json" in files:
        report = summarize_report(_safe(root, "report.json"))
        if "drift" in report:
            data["drift"] = ("report.json", report["drift"])
        if report.get("classification"):
            data["new_errors"] = ("report.json", classification(report["classification"]))
    if "board-compare.json" in files:
        data["board_cases"] = ("board-compare.json", validate_comparison(_safe(root, "board-compare.json")))
    return data


class Library:
    def __init__(self, root=None):
        self.root = Path(root).resolve(strict=True) if root else None
        if self.root and not self.root.is_dir():
            raise ValueError("实验库需要本机目录。")
        self.bundled = {r["id"]: r for r in read_json(CATALOG)["records"]} if CATALOG.exists() else {}
        if "qwen" in self.bundled:
            new = confirmation(self.bundled["qwen"]["facts"]["rkllm"])
            self.bundled["qwen-confirmation"] = make_record(
                "qwen-confirmation", "Qwen2.5 0.5B · 24 题独立复测",
                {"rkllm": ("lab_rkllm.json + lab_rkllm_inputs.json + lab_records.json", new)},
            )
            for key,title,digest in (
                ("deepseek-r1","DeepSeek R1 蒸馏版 1.5B · 两档留出验收",
                 "8c8a07ccc5e3c6dcf05c489ad27b37f9c78c36a6b8ced924d86947da607d466c"),
                ("smollm2","SmolLM2 135M · W8A8 留出验收",
                 "53a86c94a676f11c00f2c5839b1499c7fd40fc7ae9b2ac8fa6297cb9fe131dff"),
            ):
                filename="lab_"+key.replace("-","_")+".json"
                example=read_json(Path(__file__).with_name(filename))
                if canonical_digest(example)!=digest:
                    raise ValueError("内置 RKLLM 试验的文件指纹不一致。")
                report=validate_record(example["record"])
                check_plan(report,example["plan"])
                self.bundled[key]=make_record(key,title,{"rkllm":(filename,report)})
            from .learning import explain
            self.bundled["learning"]=make_record("learning","六款本地底座 · 实编对比与升级复验",explain.facts())
        self.paths = {}
        self._blocks = {}

    def index(self):
        records = list(self.bundled.values())
        paths = {}
        blocks = {}
        if self.root:
            for index, (path, dirs, files) in enumerate(os.walk(self.root, followlinks=False)):
                if index >= 512 or len(paths) >= 128:
                    break
                folder = Path(path)
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (folder / d).is_symlink())
                if len(folder.relative_to(self.root).parts) >= 5:
                    dirs.clear()
                if not set(files) & {"study.json", "patch.json", "batch.json", "rkllm.json", "schedule.json", "report.json",
                                     "board-compare.json", "board-check.json"}:
                    continue
                key = "local-" + canonical_digest(folder.relative_to(self.root).as_posix())[:16]
                try:
                    record = self._load(key, folder, include_blocks=False)
                    if record["facts"]["delivery"].get("board_failed"):
                        blocks[file_digest(folder / "acceptance.json")] = record["facts"]["board_check"]
                    if record["facts"].keys() - {"delivery"} or record["facts"]["delivery"]["verified"]:
                        paths[key] = folder
                        records.append(record)
                except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, StopIteration):
                    continue
        self._blocks = blocks
        self.paths = paths
        for record in records:
            if record["id"] in paths:
                self._apply_blocks(record, paths[record["id"]])
        return [{"id": r["id"], "title": r["title"], "tools": list(r["facts"]),
                 "verified": r["facts"]["delivery"]["verified"],
                 "group": canonical_digest(str(paths[r["id"]].parent))[:12] if r["id"] in paths else None}
                for r in records]

    def for_study(self, question, study, benchmark=None, *, preview=False):
        """Use a companion record only when the selected study and requested scope agree."""
        from .record_tools import intent
        tool = intent(question)
        if not tool:
            return None
        digest = canonical_digest(validate_study(study))
        if not preview:
            if self.root:
                self.index()
            matches = []
            for key, folder in self.paths.items():
                try:
                    if (not folder.resolve(strict=True).is_relative_to(self.root)
                            or not (folder / "study.json").is_file()
                            or canonical_digest(validate_study(_safe(folder, "study.json"))) != digest):
                        continue
                    item = self._load(key, folder)
                    if tool in item["facts"] and (tool != "delivery" or item["facts"][tool]["verified"]
                                                 or item["facts"][tool].get("board_failed")):
                        matches.append(item)
                except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, StopIteration):
                    continue
            if tool in ("board_check", "delivery"):
                for match in matches:
                    if match["facts"]["delivery"].get("board_failed"):
                        return match
            if len(matches) == 1:
                return matches[0]
            for record in self.bundled.values():
                attr = record["facts"].get("attribution")
                if attr and attr["study_sha256"] == digest and tool in record["facts"]:
                    return record
            if benchmark and tool == "drift":
                return make_record("digits-" + str(benchmark["scale"]), "均衡实测", {
                    "drift": ("drift.json", benchmark["comparison"]["equalization"]["drift"])})
        if tool == "delivery":
            return make_record("study-" + digest[:16], "实验摘要", {})
        return None

    def schedule(self, data):
        from .scheduling import schedule_payload
        jobs = data.get("jobs")
        if not isinstance(jobs, list) or not 2 <= len(jobs) <= 16:
            raise ValueError("请勾选 2 到 16 个已验收部署目录。")
        self.index()
        known = self.paths
        paths = [known[j["id"]] for j in jobs]
        if not self.root or any(not p.resolve(strict=True).is_relative_to(self.root) for p in paths):
            raise ValueError("部署包不在当前实验库。")
        if any(self.get(j["id"])["facts"]["delivery"].get("board_failed") for j in jobs):
            raise ValueError("同一验收戳的板端复核未通过，禁止调度。")
        return schedule_payload(paths, [j["mask"] for j in jobs], [j["budget_ms"] for j in jobs],
                                paths[0].parent / "schedule.json", data["rounds"])

    def get(self, key):
        if not isinstance(key, str):
            raise ValueError("无效的实验记录编号。")
        if key in self.bundled:
            return self.bundled[key]
        folder = self.paths.get(key)
        if folder is None:
            raise ValueError("找不到指定的实验记录。")
        return self._load(key, folder)

    def _apply_blocks(self, record, folder):
        """A second copy of a receipt in this library cannot override a device veto."""
        facts = record["facts"]
        if self._blocks and facts["delivery"]["verified"]:
            failure = self._blocks.get(file_digest(folder / "acceptance.json"))
            if failure:
                facts["delivery"].update(verified=False, board_failed=True)
                facts["board_check"] = failure
                record["sources"]["delivery"] = record["sources"]["board_check"] = "同一验收戳 · board-block.json"

    def _load(self, key, folder, *, include_blocks=True):
        if not folder.resolve(strict=True).is_relative_to(self.root):
            raise ValueError("记录位置已变化。")
        data = _experiment(folder, scope=self.root)
        # Only attach the public diagnostic controls to the exact package they explain.
        reference = self.bundled.get("adapt", {})
        audit = reference.get("facts", {}).get("softsign")
        if audit and "patch" in data and "board_check" in data:
            check = data["board_check"][1]
            if (check["passed"] and check["stamp_sha256"] == audit["fresh"][0]["stamp_sha256"]
                    and check["artifact_sha256"] == audit["fresh"][0]["artifact_sha256"]
                    and check["reference_sha256"] == audit["reference_sha256"]):
                data["softsign"] = (reference["sources"]["softsign"], audit)
        record = make_record(key, folder.name, data)
        if include_blocks:
            self._apply_blocks(record, folder)
        return record
