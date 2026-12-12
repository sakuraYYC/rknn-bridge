"""Check public measurements against installed workbench records. No SDK, weights or board."""

import csv
import math
from pathlib import Path
import statistics

from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.library import Library
from rknn_bridge.record_tools import ask_record, prompt_for, render
from rknn_bridge.report_checks import check_report

ROOT = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"


def verify_pairs(record):
    with (ROOT / "schedule-pairs.csv").open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = record["rounds"]
    count = record["pairs"]
    assert len(rows) == 2 * n * count
    arms = ("same", "disjoint")
    for i, row in enumerate(rows):
        pair, offset = divmod(i, 2 * n)
        order, ix = divmod(offset, n)
        assert (int(row["pair"]), int(row["order"]), row["plan"], int(row["round"])) == (
            pair + 1, order + 1, arms[(order + pair) % 2], ix + 1)
    for job in record["jobs"]:
        for arm in arms:
            reported = job[arm]
            totals, queues = [], []
            counts = [0] * count
            for row in rows:
                if row["plan"] != arm:
                    continue
                queue, run, total = (float(row[job["package"] + "_" + key + "_ms"])
                                     for key in ("queue", "run", "total"))
                assert all(math.isfinite(v) and v >= 0 for v in (queue, run, total))
                assert math.isclose(total, queue + run, abs_tol=1e-6)
                totals.append(total)
                queues.append(queue)
                counts[int(row["pair"]) - 1] += total > job["budget_ms"]
            assert counts == reported["timeouts_by_pair"] and sum(counts) == reported["timeouts"]
            assert math.isclose(statistics.mean(queues), reported["mean_queue_ms"], abs_tol=1e-9)
            assert sorted(totals)[math.ceil(.95 * len(totals)) - 1] == reported["p95_total_ms"]
    print(f"Checked {len(rows)} rounds of {len(record['jobs'])} tasks against packaged records.")


def verify_softsign(record):
    audit = read_json(ROOT / "softsign-rk3588.json")
    path = ROOT / "softsign-rk3588.csv"
    assert audit == record["softsign"] and audit["scores_sha256"] == file_digest(path)
    assert audit["reference_sha256"] == record["patch"]["original_sha256"]
    assert record["patch"]["proof"]["max_abs_error"] <= 1e-5
    assert [r["type"] for r in record["patch"]["nodes"][-1]["replacements"]] == ["Abs", "Add", "Div"]
    with path.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (8 + 8 + 32) * 64

    def measure(batch, field):
        return math.sqrt(math.fsum((float(r["reference"]) - float(r[field])) ** 2 for r in batch) / len(batch))

    parts = {}
    for stage, size in (("validation", 8), ("rejected", 8), ("fresh", 32)):
        batch = [r for r in rows if r["stage"] == stage]
        assert len(batch) == size * 64
        for i, row in enumerate(batch):
            assert (int(row["sample"]) - 1, int(row["element"])) == divmod(i, 64)
        parts[stage] = batch
    validation = parts["validation"]
    negatives = [r for r in validation if float(r["reference"]) < 0]
    others = [r for r in validation if float(r["reference"]) >= 0]
    controls = {r["method"]: r for r in audit["selection"]}
    assert set(controls) == {"submax", "abs", "negmax", "mulmax"}
    assert len({r["validation_sha256"] for r in controls.values()}) == 1
    assert len({r["pc_rmse"] for r in controls.values()}) == 1
    for key, r in controls.items():
        assert r["preflight_max_abs"] <= 1e-5
        assert r["negative"] == len(negatives) and r["positive_or_zero"] == len(others)
        for batch, metric in [(validation, "rmse"), (negatives, "negative_rmse"), (others, "nonnegative_rmse")]:
            assert math.isclose(measure(batch, key), r[metric], rel_tol=1e-12)
    assert sum(b["count"] for b in audit["bins"]) == len(validation)
    for b in audit["bins"]:
        part = [r for r in validation if b["lo"] <= float(r["reference"]) < b["hi"]]
        assert len(part) == b["count"]
        for key in controls:
            if part:
                assert math.isclose(measure(part, key), b["rmse"][key], rel_tol=1e-12)
            else:
                assert b["rmse"][key] is None
    failed = audit["rejected"]
    assert failed["pc_rmse"] <= failed["limit"] < failed["rmse"] and not failed["passed"]
    assert math.isclose(measure(parts["rejected"], "submax"), failed["rmse"], rel_tol=1e-12)
    assert len({r["holdout_sha256"] for r in audit["fresh"]}) == 1
    for row in audit["fresh"]:
        assert row["holdout_sha256"] != failed["holdout_sha256"] and row["limit"] == failed["limit"]
        assert row["passed"] and row["rmse"] <= row["limit"] and row["samples"] == 32
        assert math.isclose(measure(parts["fresh"], row["method"]), row["rmse"], rel_tol=1e-12)
    winner = audit["fresh"][0]
    assert winner["artifact_sha256"] == record["readback"]["artifact_sha256"] == record["board_check"]["artifact_sha256"]
    assert winner["rmse"] == record["board_check"]["outputs"]["scores"]["rmse"]
    print(f"Checked {len(rows)} Softsign reference values across the controls and both holdouts.")


def verify_prompts(lib):
    data = read_json(ROOT / "qwen-records.json")
    tested = set()
    for row in data["rows"]:
        record = lib.get(row["id"])
        assert row["record_sha256"] == canonical_digest(record), row["id"]
        assert row["question"] == prompt_for(row["operation"], record["facts"][row["operation"]])
        assert row["mode"] == "llm" and row["replayed"] is True
        tested.add((row["id"], row["operation"]))
    expected = {(item["id"], key) for item in lib.index() for key in item["tools"]
                if key != "delivery" or item["id"] == "mnist"}
    assert tested == expected and len(tested) == len(data["rows"]) == data["questions"] == data["replayed"]
    print(f"Checked {len(tested)} recorded {data['model']} prompt and record fingerprints.")


def verify_board(lib):
    from rknn_bridge.board import board_rows, validate_comparison
    for name, total in (("mnist", 10_000), ("stress", 245)):
        record = validate_comparison(lib.get(name)["facts"]["board_cases"], bundled=True)
        metrics = record["metrics"]
        rows = board_rows(record)
        assert [r["sample"] for r in rows] == list(range(1, total + 1))
        assert metrics["full"] and metrics["samples"] == total
        assert all(record["artifact_verified"].values())
        for method in ("candidate", "baseline"):
            for side in ("simulator", "board"):
                assert metrics[method][side]["scores_measured"] == total
        candidate = metrics["candidate"]
        if name == "mnist":
            assert not record["passed"] and record["failures"] == ["new_errors", "top1_ties"]
            assert candidate["disagreements"] == [620]
            assert candidate["simulator"]["correct"] == metrics["float_correct"] == 9890
            assert candidate["board"]["correct"] == 9891
            assert candidate["board"]["top1_ties"] == [620, 1183, 3559, 4028, 4202, 6561, 6652]
            assert candidate["board"]["new_errors"]["samples"] == [3559, 6561]
            assert candidate["board"]["rescued"] == [620, 4202, 6174]
        else:
            assert record["passed"] and not candidate["disagreements"]
            assert candidate["board"]["correct"] == 235 and not candidate["board"]["top1_ties"]
            assert metrics["baseline"]["disagreements"] == [106]
            for side, count in (("simulator", 8), ("board", 7)):
                assert sum(r["baseline"][side] != r["truth"] == r["candidate"][side] for r in rows) == count
        print(f"Checked {total} {name} rows across both methods and both runtimes.")


def verify_record_queries(lib, filename):
    data = read_json(ROOT / filename)
    rows = data["rows"]
    positives = [r for r in rows if r["expected"]]
    negatives = [r for r in rows if not r["expected"]]
    assert len(positives) == 23 and len(negatives) == 5
    for label, stats in data["metrics"].items():
        assert stats["questions"] == len(positives) and stats["negatives"] == len(negatives)
        assert stats["answered"] == sum(r[label]["correct"] for r in positives)
        assert stats["llm_correct"] == sum(r[label]["correct"] and r[label]["mode"] == "llm" for r in positives)
        assert stats["fallback"] == sum(r[label]["status"] == "fallback" for r in positives)
        assert stats["abstained"] == sum(r[label]["status"] == "insufficient_evidence" for r in negatives)
    for row in rows:
        record = lib.get(row["id"])
        assert row["record_sha256"] == canonical_digest(record)
        question = row["question"]
        rule = ask_record(record, question, "")
        assert row["rules"]["answer_sha256"] == canonical_digest(rule["answer"])
        result = row["current"]
        op = result["actual"]
        if op:
            text = render(op, record["facts"][op], question)[0]
            if result["mode"] == "rules":
                assert result["status"] == "fallback" and rule["answer"] == text
            unwanted = {"3559": "6561", "6561": "3559"}.get(row["fact"]) if op == "new_errors" else None
            assert result["correct"] and result["replayed"] and op == row["expected"]
            assert row["fact"] in text and (not unwanted or unwanted not in text)
        else:
            assert not row["expected"] and result["status"] == "insufficient_evidence"
            text = rule["answer"]
        assert result["answer_sha256"] == canonical_digest(text)
    print(f"Checked {filename}: {len(positives)} facts, {len(negatives)} abstentions.")


if __name__ == "__main__":
    library = Library()
    source = ROOT / "drift-32.json"
    assert read_json(source)["drift"] == library.get("stress")["facts"]["drift"]
    assert check_report(source, max_end_to_end_rmse=["logits=0.01"])["passed"]
    verify_pairs(library.get("schedule")["facts"]["schedule_pairs"])
    verify_softsign(library.get("adapt")["facts"])
    verify_board(library)
    verify_prompts(library)
    for filename in ("record-queries.json", "record-transfer.json"):
        verify_record_queries(library, filename)
