"""Exact scale and method lookup for the measured, bundled classification controls."""

import re
import unicodedata


DOCUMENT = "scale-results.md"
METHODS = {
    "ptq": ("原始 PTQ", r"(?:原始|普通|全模型|基线)\s*ptq|ptq\s*基线"),
    "auto-hybrid": ("SDK 自动混合量化", r"自动混合|自动量化|auto[-_ ]?hybrid|sdk\s*(?:自动|默认方案)"),
    "tune": ("混合精度搜索", r"预算搜索|混合精度搜索|搜索方案|分支搜索"),
    "cle-ptq": ("均衡后 PTQ", r"均衡|equali[sz]|(?<![a-z])cle(?![a-z])"),
}


def scale_notes(rows):
    """One literal line per method. Each sentence includes scale and method."""
    lines = ["# 手写数字量化压力对照"]
    for key, row in rows.items():
        entry = row["comparison"]
        lines.extend(["", f"## {key} 倍 · 手写数字分类 · RK3588 Toolkit2 {entry['sdk_version']} PC 模拟器"])
        for name, (title, _) in METHODS.items():
            metric = entry["methods"][name]
            vs = metric["vs_ptq"]
            changes = ""
            if vs:
                changes = f"，相对原始 PTQ 纠正 {vs['rescued']} 例，新增错误 {vs['regressed']} 例"
                if vs["first_regressions"]:
                    label = "前 5 个行号" if vs["regressed"] > 5 else "行号"
                    changes += "（" + label + " " + "、".join(map(str, vs["first_regressions"])) + "）"
            lines.append(f"{key} 倍手写数字压力实验中，{title} 答对 {metric['correct']}/{entry['test_rows']} 例"
                         f"（Top-1 {metric['top1']:.2%}），文件 {metric['bytes']} 字节，"
                         f"验证 RMSE {metric['validation_rmse']:.6g}{changes}。")
    return "\n".join(lines) + "\n"


def method_keys(text):
    return {key for key, (_, pattern) in METHODS.items() if re.search(pattern, text, re.I)}


def scales_in(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return set(re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:倍|×|x(?![a-z0-9]))", text, re.ASCII))


def measured_scales(question):
    scales = scales_in(question)
    # Distinguish a measured pressure setting from an ordinary "2x size" budget.
    if not scales or re.search(r"(?:上限|增大|缩小|允许|不超过|倍速|加速|放宽|可达|限制到|限制为)\s*\d", question):
        return set()
    if not re.search(r"手写数字|压力实验|倍率|量化|ptq|均衡|预算搜索|新增错误|错例|答对|自动混合", question, re.I):
        return set()
    return scales


def scale_lookup(pages, question):
    """Return None for normal BM25, [] for ambiguous or unmeasured controls."""
    scales = measured_scales(question)
    if not scales or not re.search(
        r"纠正|错误|退化|错例|错了|几例|答对|准确率|正确率|top.?1|字节|大小|多大|体积|验证.*rmse|对照|对比|成绩",
        question, re.I
    ):
        return None
    if len(scales) != 1 or not (source := pages.get(next(iter(scales)))):
        return []
    selected = method_keys(question)
    if not selected and re.search(r"ptq", question, re.I):
        selected = {"ptq"}
    hit = dict(source, id="K1", score=None, match="scale")
    if len(selected) == 1 and not re.search(r"对比|相比|比较|分别|哪种|哪个", question):
        index = list(METHODS).index(next(iter(selected)))
        hit["excerpt"] = source["excerpt"].splitlines()[index]
        line = hit["lines"][0] + index
        hit["lines"] = [line, line]
    return [hit]
