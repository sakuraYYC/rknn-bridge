"""Build grounded, follow-up diagnostics from a specific probe run or evaluate report."""

import json
import re
import sys
from dataclasses import dataclass

from . import lab_help
from .lab_audio import compare_audio


_ACTIONS = {
    "record": ("降低采集增益后重录", "保持声源、距离和时长一致，重新采集并比较满幅样点比例。已削掉的波峰无法靠数字衰减还原。"),
    "level": ("排查输入电平", "检查静音和通道设置，用同一句话固定距离复录，再核对 RMS、活动帧和削波。"),
    "rate": ("核对采样率", "先确认目标模型的采样率，按需要重采样，再检查音高和时长。仅改 WAV 文件头会改变播放速度。"),
    "match": ("统一对照条件", "用同样的采样率、时长和内容各录一次，只改变待验证的设置，重新建立基线。"),
    "listen": ("复核波形与听感", "回听满幅或低电平位置，核对爆音、噪声和语音缺失。活动帧比例只表示信号能量。"),
    "recognition": ("用标注语音检验识别率", "选同一批带转写的语句，用两档增益分别采集。固定识别模型和解码参数，按句比较字错率，单独统计安静和嘈杂场景。"),
    "quiet": ("检查低增益下的弱音丢失", "固定麦克风距离，在两档增益下录制同样的轻声短句。对齐句首和句尾，检查弱音是否跌破活动门限，并核对有没有漏字。"),
    "repeat": ("建立对照录音", "把本次结果保存为基线，保持声源与距离一致，只改一个采集设置后再运行诊断。"),
    "split": ("重新划分验证集", "按原始录音会话或样本来源划分校准和验证数据，再运行 evaluate 和 check-report --require-disjoint。"),
    "sample": ("复查误差最大的样本", "按所选输出的最差样本编号查找验证清单中对应的输入。复核轴序、缩放及归一化，再用相同配置评估。"),
    "precision": ("做一次分支精度实验", "用 layers 查看实际候选层。每次只调整一个分支的精度，固定验证集并用 evaluate --against 对比各输出。"),
    "baseline": ("补测基线", "用相同的模型、预处理和验证清单运行 evaluate --against，比较同一输出在两套配置下的 RMSE。"),
    "board": ("核验部署收益", "在同一开发板预热并复用相同输入，记录任务准确率和 P50、P95 延迟，结合实际容忍度决定是否采用。"),
}

# In a matched recording experiment, task performance cannot be used to infer
# clipping. Ask for an experimental design, not a second measurement verdict.
_CONTROLS = {
    "声源和距离": "固定说话人、音量和麦克风位置，排除声源强弱变化。",
    "背景噪声": "在相同噪声条件下成对比较，避免把环境变安静当成增益调整的收益。",
    "录音内容": "用相同的语句和停顿位置复录，排除内容差异对活动帧比例的影响。",
    "自动增益": "保持设备的自动增益和降噪设置一致，核对前端是否又调整了电平。",
}

_PURPOSES = {
    "quiet": "电平或活动帧下降时，轻声和句尾可能更难被检测到。",
    "recognition": "满幅比例衡量波形触顶的程度，识别错误需要对照文字标注单独统计。",
    "listen": "相同的电平也可能对应不同的爆音、噪声和清晰度，需要对齐内容试听。",
    "record": "当前仍有满幅风险，降低采集增益后重录可以检验失真是否来自输入过载。",
    "level": "低电平可能掩盖目标声音，需要区分静音、距离过远和增益过小。",
    "rate": "采样率决定每个时间窗的样点数，需要先确认目标模型的输入约定。",
}


@dataclass
class Case:
    domain: str
    # UI label, measured value, compact interpretation for the local model.
    facts: list[tuple[str, str, str]]
    choices: list[str]
    summary: str
    comparison: str = ""


def _direction(delta):
    return "上升" if delta > 0 else "下降" if delta < 0 else "持平"


def audio_case(current, baseline):
    m = current["metrics"]
    clipped = m["clipped_fraction"]
    level = "电平过低" if m["rms_dbfs"] < -40 else "电平高于或等于静音检查阈值"
    facts = [
        ("满幅样点", f"占比 {clipped:.2%}，峰值 {m['peak_dbfs']:.2f} dBFS",
         "可能削波" if clipped >= 0.01 else "少量满幅样点" if clipped else "未测到满幅样点"),
        ("电平", f"RMS {m['rms_dbfs']:.2f} dBFS，活动帧 {m['active_frame_fraction']:.2%}",
         level + ("，没有活动帧" if not m["active_frame_fraction"] else "，有活动帧")),
        ("输入", f"{m['sample_rate_hz']} Hz，{m['duration_ms']:.1f} ms",
         "采样率" + ("符合" if m["sample_rate_hz"] == 16000 else "不符合") + "演示模型要求"),
    ]
    if m.get("clip_start_ms") is not None:
        facts.append(("首末满幅样点范围", f"{m['clip_start_ms']:.2f} 至 {m['clip_end_ms']:.2f} ms，期间可能有间隔",
                      "已定位首末满幅样点，期间可能有间隔"))
    actions = []
    if m["clipped_fraction"] >= 0.01:
        actions.append("record")
    if m["rms_dbfs"] < -40:
        actions.append("level")
    if m["sample_rate_hz"] != 16000:
        actions.append("rate")
    summary = " ".join(current["findings"])
    if baseline:
        b = baseline["metrics"]
        diff = compare_audio(m, b)
        facts.extend([
            ("基线", f"{b['sample_rate_hz']} Hz，{b['duration_ms']:.1f} ms，满幅 {b['clipped_fraction']:.2%}，"
                     f"RMS {b['rms_dbfs']:.2f} dBFS，活动帧 {b['active_frame_fraction']:.2%}",
             "基线与当前采样率和时长一致" if diff["comparable"] else "采样率或时长不一致，须先统一条件"),
            ("当前减基线", f"满幅 {diff['clipped_delta_pp']:+.2f} 个百分点，RMS {diff['rms_delta_db']:+.2f} dB，"
                          f"活动帧 {diff['active_delta_pp']:+.2f} 个百分点",
             f"相对基线，满幅占比{_direction(diff['clipped_delta_pp'])}，RMS{_direction(diff['rms_delta_db'])}，"
             f"活动帧比例{_direction(diff['active_delta_pp'])}"),
        ])
        summary = diff["summary"] + " " + summary
        if not diff["comparable"]:
            return Case("audio", facts, ["match"], summary)
        change = facts[-1][2]
        if diff["rms_delta_db"] < 0 or diff["active_delta_pp"] < 0:
            actions.append("quiet")
        actions.extend(["recognition", "listen"])
        return Case("audio", facts, actions, summary, change + "。仅凭这些指标无法判断识别率。")
    actions.extend(["repeat", "listen", "recognition"])
    return Case("audio", facts, actions, summary)


def report_case(report, output, max_rmse=None):
    rows = report["outputs"]
    if max_rmse is not None and (not output or type(max_rmse) not in (int, float)
                                 or not 0 <= max_rmse <= sys.float_info.max):
        raise ValueError("请为单一输出指定有限、非负的 RMSE 上限。")
    if output is not None:
        rows = [r for r in rows if r["name"] == output]
        if not rows:
            raise ValueError("选定的输出不存在，请重新选择。")
    # Keep the model's prompt small. The full table remains available in the UI.
    if len(rows) > 6:
        raise ValueError("报告输出超过六个，请选择一个输出后再分析。")
    overlap, prior = report["overlap_rows"], report["baseline_overlap_rows"]
    counts = f"共 {report['samples']} 组，当前方案重叠 {overlap} 组"
    if prior is not None:
        counts += f"，基线重叠 {prior} 组"
    full = report.get("overlap_basis") == "tensors" and (
        prior is None or report.get("baseline_overlap_basis") == "tensors")
    counts += "（已比较输入张量）" if full else "（部分或全部仅比较文件字节）"
    note = "输入张量未发现重复" if full else "未发现重复，尚需核对输入张量"
    facts = [("验证与校准", counts, "校准与验证样本有重叠，先重新划分" if overlap or prior else note)]
    actions, conclusions = [], []
    if overlap or prior:
        conclusions.append("校准与验证存在重叠，应先换用独立验证集。")
    for i, row in enumerate(rows, ord("B")):
        alias = chr(i)
        delta = row["rmse_delta"]
        measurement = f"当前 RMSE {row['rmse']:.6g}，当前单样本 MAE 最大的是第 {row['worst_sample']} 组"
        peak = row.get("squared_error_peak")
        if peak and peak["share"]:
            measurement += f"，第 {peak['sample']} 组占当前平方误差总和的 {peak['share']:.2%}"
        if delta is not None:
            direction = _direction(delta)
            measurement += f"，基线 RMSE {row['baseline_rmse']:.6g}，变化 {delta:+.6g}（{direction}）"
            conclusions.append(f"输出 {alias} 的 RMSE 相对基线{direction}。")
        note = "只有当前方案，缺少基线" if delta is None else f"相对自身基线 RMSE {direction}"
        facts.append((f"输出 {alias} · {row['name']}", measurement, "该输出" + note + "，已定位最差样本"))
    if max_rmse is not None:
        row = rows[0]
        verdict = "当前方案达标" if row["rmse"] <= max_rmse else "当前方案超限"
        if prior is not None:
            verdict += "，基线达标" if row["baseline_rmse"] <= max_rmse else "，基线超限"
        facts.append(("所选输出的 RMSE 上限", f"{max_rmse}，{verdict}", "按用户设定的 RMSE 上限，" + verdict))
        conclusions.append(f"按指定上限，{verdict}。")
    classes = report.get("classification")
    if classes and (output is None or output == classes["output"]):
        rates = classes["top1"]
        base = "baseline" if "baseline" in rates else "reference"
        paired = classes["vs_" + base]
        reference = "基线" if base == "baseline" else "ONNX"
        diff = f"相对{reference}，Top-1 准确率{_direction(rates['candidate'] - rates[base])}"
        value = f"当前 {rates['candidate']:.2%}，ONNX {rates['reference']:.2%}"
        if base == "baseline":
            value += f"，基线 {rates[base]:.2%}"
        conclusions.append(f"{diff}，纠正 {paired['rescued']} 例，新增错误 {paired['regressed']} 例。")
        if classes.get("per_class"):
            first = classes["per_class"][0]
            vs = first["vs_reference"]
            if vs["regressed"]:
                lost = vs["first_regression"]
                detail = (f"类别 {first['label']} 共 {first['samples']} 例，相对 ONNX 纠正 {vs['rescued']} 例，"
                          f"新增错误 {vs['regressed']} 例，第 {lost['row']} 组误判为 {lost['predicted']}。")
                value += "。" + detail
                conclusions.append(detail)
        facts.append(("有标注的 Top-1", value, diff))
    if overlap or prior:
        return Case("report", facts, ["split"], "".join(conclusions))
    if prior is None:
        actions.append("baseline")
        conclusions.append("当前只有一套配置，无法判断相对变化。")
    if (max_rmse is not None and rows[0]["rmse"] > max_rmse) or any(
            (row["rmse_delta"] or 0) > 0 for row in rows):
        actions.append("precision")
    actions.append("sample")
    if max_rmse is None or rows[0]["rmse"] <= max_rmse:
        actions.append("board")
    return Case("report", facts, actions, "".join(conclusions))


def _review(question, evidence, case, previous, sources, model):
    # Only server-computed observations enter the prompt. Keep names and exact
    # numbers on the server for display so a small model needn't transcribe them.
    facts = {e["id"]: row[2] for e, row in zip(evidence, case.facts, strict=True)}
    choices = case.choices
    if case.comparison and previous and re.search("还|另|其他|代价|遗漏|除此", question):
        choices = [key for key in choices if _ACTIONS[key][0] != previous["建议"]]
    schema = {
        "type": "object", "additionalProperties": False,
        "required": ["references", "action", "diagnosis"],
        "properties": {
            "references": {"type": "array", "items": {"type": "string", "enum": list(facts)},
                           "minItems": 1, "maxItems": 4},
            "action": {"type": "string", "enum": choices},
            "diagnosis": {"type": "string", "minLength": 8, "maxLength": 96},
        },
    }
    prompt = {"实测": facts, "可选行动": {k: _ACTIONS[k][0] for k in choices}}
    if sources:
        prompt["手册"] = sources[0]["excerpt"].split("。")[0] + "。"
    if previous:
        prompt["上轮讨论"] = previous
    if case.comparison:
        prompt["已核实"] = case.comparison
        schema["required"] = ["references", "action", "control"]
        del schema["properties"]["diagnosis"]
        schema["properties"]["control"] = {"type": "string", "enum": list(_CONTROLS)}
    prompt["问题"] = question
    system = ("你是端侧测试工程师。界面已给出实测结论。根据用户问题，选择证据和下一项实验，"
              "用两句短话说明为什么做这项实验、它能排除什么影响。不要重判实测结果或写数字。")
    if case.comparison:
        system = ("语音实验设计。根据当前问题选择最相关的实测证据、复测行动和需要固定的变量。"
                  "识别率要用标注语音验证。询问降低增益的代价时，关注弱音丢失。")
    result = lab_help.chat(model, system, json.dumps(prompt, ensure_ascii=False), schema)
    generated = json.loads(result["answer"])
    refs, action = generated["references"], generated["action"]
    if (set(generated) != set(schema["required"])
            or not isinstance(refs, list) or not 1 <= len(refs) <= 4
            or any(ref not in facts for ref in refs) or action not in choices):
        raise ValueError("模型建议无法溯源。")
    if case.comparison:
        control = generated["control"]
        detail = _PURPOSES[action] + _CONTROLS[control]
        result["control"] = control
        refs = set(refs) | {evidence[-1]["id"]}
    else:
        detail = generated["diagnosis"]
        if not isinstance(detail, str) or not 1 <= len(detail.strip()) <= 96:
            raise ValueError("模型建议不完整。")
        detail.encode("utf-8")
        if any(c.isdecimal() for c in detail):
            raise lab_help.ModelUnavailable("模型复述了数值，已改用原始指标和规则结果。")
    if case.domain == "report":
        # Keep every output's alias visible when comparing multiple branches.
        refs = set(refs) | set(facts).difference({"A"})
        if action == "split":
            refs.add("A")
    result.update(answer=detail.strip(), verified=case.comparison or case.summary,
                  evidence=[e for e in evidence if e["id"] in refs],
                  actions=[_action(action)])
    return result


def _action(name):
    title, detail = _ACTIONS[name]
    return {"title": title, "detail": detail}


def review(question, case, model, previous=None):
    evidence = [{"id": chr(65 + i), "label": label, "value": value}
                for i, (label, value, _) in enumerate(case.facts)]
    if case.domain == "report":
        titles = {"混合精度与输出误差", "量化校准集与独立验证集", "板端延迟与模拟器"}
        topic = "校准集与验证集" if "split" in case.choices else "输出误差 RMSE"
    else:
        titles = {"削波与峰值", "静音、响度与活动帧", "采样率与输入格式", "帧能量与模型输入布局"}
        topic = {"rate": "采样率", "level": "静音"}.get(case.choices[0], "削波")
    sources = lab_help._retrieve(f"{question} {topic}", titles=titles)
    result = {"mode": "rules", "answer": case.summary, "actions": [_action(case.choices[0])],
              "evidence": evidence, "sources": sources}
    return lab_help.with_model(result, model, _review, question, evidence, case, previous, sources)
