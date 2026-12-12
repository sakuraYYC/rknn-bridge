"""Check public measurements against installed workbench records. No SDK, weights or board."""

import csv
import math
from pathlib import Path
import statistics

from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.library import Library
from rknn_bridge.record_tools import TOOLS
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


def verify_prompts(lib):
    data = read_json(ROOT / "qwen-records.json")
    tested = set()
    for row in data["rows"]:
        assert row["record_sha256"] == canonical_digest(lib.get(row["id"])), row["id"]
        assert row["question"] == TOOLS[row["operation"]][1]
        assert row["mode"] == "llm" and row["replayed"] is True
        tested.add((row["id"], row["operation"]))
    expected = {(item["id"], key) for item in lib.index() for key in item["tools"]
                if key != "delivery" or item["id"] == "mnist"}
    assert tested == expected and len(tested) == len(data["rows"]) == data["questions"] == data["replayed"]
    print(f"Checked {len(tested)} recorded {data['model']} prompt and record fingerprints.")


if __name__ == "__main__":
    library = Library()
    source = ROOT / "drift-32.json"
    assert read_json(source)["drift"] == library.get("stress")["facts"]["drift"]
    assert check_report(source, max_end_to_end_rmse=["logits=0.01"])["passed"]
    verify_pairs(library.get("schedule")["facts"]["schedule_pairs"])
    verify_prompts(library)
