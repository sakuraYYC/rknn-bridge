"""Reproducible offline language-model acceptance, independent of the lab's explainer."""

import math
from pathlib import Path
import re
import subprocess
import tempfile

from . import llm_preflight
from .fingerprints import file_digest as digest
from .json_input import canonical_digest, read_json
from .recipe import write_json_new

VERSION = "1.3.1"
IMAGE = "rknn-bridge/rkllm:" + VERSION
# Rockchip RKLLM SDK 1.3.1, table 3-3. Versioned independently of Toolkit2.
_GROUP4 = ("w4a16_g32", "w4a16_g64", "w4a16_g128")
SUPPORT = {
    "rk3588": (3, ("w8a8", "w8a8_g128", "w8a8_g256", "w8a8_g512")),
    "rk3576": (2, ("w4a16", *_GROUP4, "w8a8")),
    "rv1126b": (1, ("w4a16", *_GROUP4, "w8a8")),
    "rk3562": (1, ("w8a8", *_GROUP4, "w4a8_g32")),
}


def model_hash(path):
    if path.is_file():
        return digest(path)
    files = sorted(p for p in path.rglob("*") if p.is_file() and
                   p.suffix in {".safetensors", ".json", ".txt", ".model"} and ".cache" not in p.parts)
    if not any(p.suffix == ".safetensors" for p in files) or not (path / "config.json").is_file():
        raise ValueError("浮点参考目录需要 config.json、分词器和 safetensors 权重。")
    return canonical_digest({p.relative_to(path).as_posix(): digest(p) for p in files})


def _texts(data, seen):
    if not isinstance(data, list) or not data:
        raise ValueError("问答集需要非空 JSON 数组。")
    unique = []
    for row in data:
        if (not isinstance(row, dict) or set(row) != {"input", "target"}
                or not all(isinstance(s, str) and s.strip() for s in row.values())):
            raise ValueError("问答集每项必须包含非空的 input 和 target 字符串。")
        key = llm_preflight.question_key(row["input"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def datasets(calibration, holdout):
    seen = set()
    cal = _texts(calibration, seen)
    test = _texts(holdout, seen)
    if not test:
        raise ValueError("内容去重后没有独立留出问题。")
    info = {k: {"samples": len(retained), "removed": len(source) - len(retained),
                "sha256": canonical_digest(retained)}
            for k, retained, source in (("calibration", cal, calibration), ("holdout", test, holdout))}
    return cal, test, info


def _number(x):
    try:
        return type(x) in (float, int) and math.isfinite(x)
    except OverflowError:
        return False


def validate_job(target, dtype, cores, rate, context):
    if target not in SUPPORT or dtype not in SUPPORT[target][1]:
        raise ValueError(f"RKLLM {VERSION} 不支持该芯片与量化类型组合。")
    if type(cores) is not int or not 1 <= cores <= SUPPORT[target][0]:
        raise ValueError(f"{target} 不支持指定的 NPU 核心数。")
    if not _number(rate) or not 0 <= rate < 1:
        raise ValueError("hybrid_rate 必须在 [0, 1) 内。")
    if type(context) is not int or context < 2:
        raise ValueError("max_context 必须是正整数且至少为 2。")


def _limits(max_ppl, min_agreement):
    if not _number(max_ppl) or max_ppl < 1 or not _number(min_agreement) or not 0 <= min_agreement <= 1:
        raise ValueError("困惑度上限必须至少为 1，逐 token 一致率阈值需在 [0,1]。")


def summarize(scores, max_ppl, min_agreement):
    _limits(max_ppl, min_agreement)
    if not isinstance(scores, list) or not scores:
        raise ValueError("缺少逐问题的得分。")
    for row in scores:
        if (not isinstance(row, dict) or set(row) != {"tokens", "matches", "float_nll", "quantized_nll"}
                or type(row["tokens"]) is not int or type(row["matches"]) is not int
                or not 0 <= row["matches"] <= row["tokens"] or row["tokens"] < 1
                or any(not _number(row[k]) or row[k] < 0 for k in ("float_nll", "quantized_nll"))):
            raise ValueError("无效的 token 统计。")
    totals = {k: sum(row[k] for row in scores) for k in scores[0]}
    count = totals["tokens"]
    agreement = totals["matches"] / count
    try:
        ppl = math.exp(totals["quantized_nll"] / count)
        fp = math.exp(totals["float_nll"] / count)
    except OverflowError as exc:
        raise ValueError("困惑度数值溢出。") from exc
    if not math.isfinite(fp) or not math.isfinite(ppl):
        raise ValueError("困惑度数值溢出。")
    failures = []
    if ppl > max_ppl:
        failures.append("max_perplexity")
    if agreement < min_agreement:
        failures.append("min_token_agreement")
    return {"tokens": count, "matches": totals["matches"], "float_perplexity": fp,
            "perplexity": ppl, "token_agreement": agreement, "failures": failures,
            "passed": not failures}


def _worker(hf, gguf, job, data, out):
    from .runner import ensure_image
    ensure_image({"image": IMAGE, "family": "rkllm"})
    with tempfile.TemporaryDirectory(prefix="rkllm-") as tmp:
        root = Path(tmp)
        for name, obj in dict(data, job=job).items():
            write_json_new(root / (name + ".json"), obj)
        mounts = [(hf, "/hf:ro"), (root, "/job:ro"), (out, "/out:rw"),
                  (Path(__file__).with_name("sdk_llm.py"), "/worker.py:ro")]
        if gguf:
            mounts.append((gguf, "/source.gguf:ro"))
        cmd = ["docker", "run", "--rm", "--network", "none", "--platform", "linux/amd64",
               "--workdir", "/tmp", "--env", "HOME=/tmp"]
        for path, name in mounts:
            cmd += ["--volume", f"{path.resolve()}:{name}"]
        subprocess.run([*cmd, IMAGE, "python3", "/worker.py"], check=True)


def _invoke(worker,hf,gguf,job,data,out,expected):
    try:
        worker(hf,gguf,job,data,out)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"RKLLM {job['stage']} 阶段失败，容器退出码 {exc.returncode}。") from exc
    for name in expected:
        path=out/name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"RKLLM {job['stage']} 未生成有效的 {name}，请检查 SDK 日志、模型架构与混合比例。")


def experiment(model, calibration, holdout, output, *, target="rk3588", dtype="w8a8", cores=3,
               rates=(0.0, 0.5), budget=2, max_ppl=60.0, min_agreement=0.94, context=512,
               reference=None, worker=_worker,skip_unsupported=False):
    source,hf,gguf=llm_preflight.source_paths(model,reference)
    target, dtype = target.lower(), dtype.lower()
    config=dict(target=target,dtype=dtype,cores=cores,context=context,rates=rates,budget=budget)
    preflight=(llm_preflight.inspect(source, reference=hf, **config) if gguf
               else llm_preflight.probe(hf,**config))
    if not preflight["passed"]:
        allowed=[v["hybrid_rate"] for v in preflight["schedule"] if v["status"]=="planned"]
        if not skip_unsupported or not allowed:
            reason=next(v["reason"] for v in preflight["schedule"] if v["status"]=="blocked")
            raise ValueError(reason+(" 也可用 --skip-unsupported 仅运行预算内兼容的档位。" if allowed else ""))
        rates=allowed
    _limits(max_ppl, min_agreement)
    cal, test, provenance = datasets(read_json(calibration), read_json(holdout))
    hf_hash = model_hash(hf)
    recipe = dict(target=target, quantized_dtype=dtype, num_npu_core=cores, max_context=context,
                  format="gguf" if gguf else "huggingface", quantized_algorithm="normal",
                  optimization_level=1)
    record = dict(kind="rkllm", schema_version=1, version=VERSION, model=source.name,
                  model_sha256=digest(source) if gguf else hf_hash, reference_sha256=hf_hash,
                  datasets=provenance, budget=budget, requested_rates=list(rates),
                  limits=dict(max_perplexity=max_ppl, min_token_agreement=min_agreement),
                  reference="Hugging Face float32 CPU", backend="RKLLM get_logits PC",
                  trials=[])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json_new(output/"preflight.json",preflight)
    write_json_new(output / "plan.json", dict(record, recipe=recipe))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _invoke(worker,hf,None,dict(recipe,stage="reference"),{"calibration":cal,"holdout":test},
                    Path(tmp),["reference.json"])
            ref = read_json(Path(tmp) / "reference.json")
        if (not isinstance(ref,list) or len(ref)!=len(test) or any(
            not isinstance(r,dict) or not _number(r.get("nll")) or r["nll"]<0
            or not isinstance(r.get("top"),list) or not 0<len(r["top"])<=context
            or any(type(v) is not int or v<0 for v in r["top"]) for r in ref)):
            raise ValueError("浮点参考结果缺少逐题 token 或有效的损失值。")
    except (ValueError,OSError,RuntimeError) as exc:
        write_json_new(output/"failure.json", {
            "kind":"rkllm_incomplete","schema_version":1,"failed":"reference","recipe":recipe,
            "completed":[],"attempts":0,"accepted":[],
        })
        raise ValueError(f"浮点参考未完成，尚未消耗编译预算。{exc}") from exc
    for i, rate in enumerate(rates[:budget]):
        d = output / f"L{i:02}"
        d.mkdir()
        spec = dict(recipe, hybrid_rate=rate)
        write_json_new(d / "recipe.json", spec)
        try:
            _invoke(worker,hf,source if gguf else None,dict(spec,stage="build"),
                    {"calibration":cal,"reference":ref},d,["scores.json","model.rkllm"])
            scores = read_json(d / "scores.json")
            if not isinstance(scores,list) or len(scores) != len(test):
                raise ValueError("RKLLM 导出未覆盖所有留出文本。")
            result = summarize(scores, max_ppl, min_agreement)
            if any(s["tokens"] != len(r["top"]) or s["float_nll"] != r["nll"]
                   for s, r in zip(scores, ref, strict=True)):
                raise ValueError("浮点 token 序列与候选结果不匹配。")
            artifact_sha256=digest(d / "model.rkllm")
        except (ValueError, OSError, RuntimeError) as exc:
            write_json_new(output/"failure.json", {
                "kind":"rkllm_incomplete","schema_version":1,"failed":d.name,"recipe":spec,
                "completed":[t["id"] for t in record["trials"]],"attempts":i+1,"accepted":[],
            })
            raise ValueError(f"{d.name} 编译未完成，已保留前面各档的实测文件。{exc}") from exc
        record["trials"].append(dict(id=d.name, recipe=spec, scores=scores,
                                      artifact_sha256=artifact_sha256, **result))
    record["accepted"] = [t["id"] for t in record["trials"] if t["passed"]]
    record["recommendation"] = "accepted" if record["accepted"] else "rejected"
    record["skipped"] = len(rates) - len(record["trials"])
    return write_json_new(output / "rkllm.json", record)


def validate_record(record):
    """Recompute PPL and agreement from token-weighted scores, never trust the displayed verdict."""
    if (not isinstance(record, dict) or type(record.get("schema_version")) is not int or record.get("schema_version") != 1
            or record.get("kind") != "rkllm" or record.get("version") != VERSION
            or not isinstance(record.get("model"), str) or not record["model"].strip()
            or not isinstance(record.get("trials"), list) or not record["trials"]
            or not isinstance(record.get("requested_rates"), list)
            or not all(_number(x) and 0 <= x < 1 for x in record["requested_rates"])
            or len(record["requested_rates"]) != len(set(record["requested_rates"]))
            or type(record.get("budget")) is not int or record["budget"] < 1
            or len(record["trials"]) != min(len(record["requested_rates"]), record["budget"])
            or type(record.get("skipped")) is not int
            or record["skipped"] != len(record["requested_rates"]) - len(record["trials"])):
        raise ValueError("RKLLM 版本或预算记录不一致。")
    for part in ("calibration", "holdout"):
        info = record["datasets"][part]
        if (type(info.get("samples")) is not int or info["samples"] < 1
                or type(info.get("removed")) is not int or info["removed"] < 0
                or not re.fullmatch("[0-9a-f]{64}", info["sha256"])):
            raise ValueError("RKLLM 文本集指纹或样本数无效。")
    if (record["datasets"]["calibration"]["sha256"] == record["datasets"]["holdout"]["sha256"]
            or record["reference"] != "Hugging Face float32 CPU" or record["backend"] != "RKLLM get_logits PC"
            or not all(re.fullmatch("[0-9a-f]{64}", record[k]) for k in ("model_sha256", "reference_sha256"))):
        raise ValueError("RKLLM 数据独立性或浮点参考信息无效。")
    limits = record["limits"]
    rows = []
    gold = None
    for i, trial in enumerate(record["trials"]):
        spec = trial["recipe"]
        validate_job(spec["target"], spec["quantized_dtype"], spec["num_npu_core"],
                     spec["hybrid_rate"], spec["max_context"])
        if (spec.get("quantized_algorithm") != "normal" or type(spec.get("optimization_level")) is not int
                or spec.get("optimization_level") != 1
                or spec["format"] not in {"huggingface", "gguf"}
                or spec["format"] == "huggingface" and record["model_sha256"] != record["reference_sha256"]
                or spec != dict(record["trials"][0]["recipe"], hybrid_rate=spec["hybrid_rate"])):
            raise ValueError("两档 RKLLM 配方须保持模型、芯片、精度和核心数一致。")
        scores = trial["scores"]
        calculated = summarize(scores, limits["max_perplexity"], limits["min_token_agreement"])
        fingerprint = [(s["tokens"], s["float_nll"]) for s in scores]
        if (trial["id"] != f"L{i:02d}" or spec["hybrid_rate"] != record["requested_rates"][i]
                or len(scores) != record["datasets"]["holdout"]["samples"]
                or (gold is not None and fingerprint != gold)
                or any(type(trial.get(k)) is not type(v) or trial[k] != v for k, v in calculated.items())
                or not re.fullmatch("[0-9a-f]{64}", trial["artifact_sha256"])):
            raise ValueError("RKLLM 配方、留出得分或验收结论不一致。")
        gold = fingerprint
        rows.append({**{k: trial[k] for k in ("id", "recipe", "artifact_sha256", "scores")}, **calculated})
    passed = [t["id"] for t in rows if t["passed"]]
    if record["accepted"] != passed or record["recommendation"] != ("accepted" if passed else "rejected"):
        raise ValueError("RKLLM 推荐状态与留出门禁矛盾。")
    return {**record, "trials": rows}


def replay_limits(path, *, max_ppl, min_agreement):
    """Post-hoc sensitivity analysis only, never modifies the original acceptance."""
    original = validate_record(read_json(path))
    return {"kind": "rkllm_preview", "schema_version": 1, "source_sha256": digest(path),
            "preview": True, "limits": {"max_perplexity": max_ppl, "min_token_agreement": min_agreement},
            "trials": [{"id": t["id"], **summarize(t["scores"], max_ppl, min_agreement)}
                       for t in original["trials"]]}


def board_stats(path, trial, result, log):
    """Ignore even finite vendor statistics when the raw runtime logged execution errors."""
    original = validate_record(read_json(path))
    matches = [t for t in original["trials"] if t["id"] == trial]
    raw = read_json(result)
    if (not matches or raw.get("kind") != "rkllm_runtime" or raw.get("source") != "RKLLMPerfStat"
            or raw.get("artifact_sha256") != matches[0]["artifact_sha256"]):
        raise ValueError("RKLLM 运行时日志与该配方的产物不匹配。")
    trace = Path(log).read_text(encoding="utf-8", errors="replace")
    errors = len(re.findall(r"(?im)^\s*E\s+rkllm:", trace))
    record = {"kind": "rkllm_board", "trial": trial, "source_sha256": digest(path),
              "artifact_sha256": raw["artifact_sha256"], "log_sha256": digest(log),
              "runtime_sha256": digest(result), "errors": errors, "valid": False}
    version = re.search(r"rknpu driver version:\s*(\d+\.\d+\.\d+)", trace)
    if version:
        record["driver"] = version[1]
    if (not version or f"rkllm-runtime version: {VERSION}" not in trace
            or f"rkllm-toolkit version: {VERSION}" not in trace):
        return dict(record, reason="missing_runtime_identity")
    if (tuple(map(int, version[1].split("."))) < (0, 9, 7) or errors
            or re.search(r"(?i)driver version is too low|run failed|error:", trace)):
        return dict(record, reason="runtime_error")
    ms, tokens = raw.get("generate_ms"), raw.get("generate_tokens")
    if type(tokens) is not int or tokens <= 0 or not _number(ms) or ms <= 0:
        raise ValueError("RKLLM 板端计时无效。")
    record.update(valid=True, tokens_per_second=tokens * 1000 / ms)
    if _number(raw.get("vmhwm_mb")) and raw["vmhwm_mb"] > 0:
        record["vmhwm_mb"] = raw["vmhwm_mb"]
    return record
