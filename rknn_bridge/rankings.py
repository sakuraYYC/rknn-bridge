"""Optional per-sample evidence about classification score ties."""

import csv
import math
from pathlib import Path

from .fingerprints import file_digest

HEADER = ["sample", "first", "first_score", "second", "second_score"]


def check_pair(pair, predicted, classes):
    first, a, second, b = pair
    if (type(first) is not int or type(second) is not int or first != predicted
            or not 0 <= first < classes or not 0 <= second < classes or first == second
            or type(a) not in (int, float) or type(b) not in (int, float)
            or not math.isfinite(a) or not math.isfinite(b) or a < b or (a == b and first > second)):
        raise ValueError("前两名分数、预测类别或并列顺序无效。")
    return a == b


def export_top2(path, ranks, predicted, classes):
    if not isinstance(ranks, list) or len(ranks) != len(predicted):
        raise ValueError("评估缺少逐例分类分数。")
    count = 0
    with path.open("x", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for i, (pair, label) in enumerate(zip(ranks, predicted, strict=True), 1):
            count += check_pair(pair, label, classes)
            writer.writerow([i, *pair])
    return {"sha256": file_digest(path), "samples": len(ranks), "ties": count}


def read_top2(folder, method, source):
    path = Path(folder) / (method + "-top2.csv")
    report = source[method].get("top2")
    labels = source["classification"]
    if not report or path.is_symlink() or not path.is_file() or file_digest(path) != report["sha256"]:
        raise ValueError("分类分数文件缺失或与评估报告哈希不符。")
    scores = []
    count = 0
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError("分类分数文件表头无效。")
        for i, (row, predicted) in enumerate(zip(reader, labels[method], strict=True), 1):
            sample, first, a, second, b = row
            if int(sample) != i:
                raise ValueError("前两名分数对应的样本编号不一致。")
            pair = [int(first), float(a), int(second), float(b)]
            count += check_pair(pair, predicted, labels["classes"])
            scores.append(pair)
    if count != report["ties"] or len(scores) != report["samples"]:
        raise ValueError("分类分数统计与评估报告不符。")
    return scores
