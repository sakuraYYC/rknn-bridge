"""Collect alternating same-core and disjoint runs with the native runner. Python 3.8+, stdlib only."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(runner, fleet, output, pairs):
    if type(pairs) is not int or not 2 <= pairs <= 32 or pairs % 2:
        raise ValueError("Use an even number of pairs from 2 to 32.")
    plans = [fleet / "same.json", fleet / "schedule.json"]
    frozen = [digest(p) for p in plans]
    configs = [json.loads(p.read_bytes()) for p in plans]
    masks = [[j.pop("mask") for j in p["jobs"]] for p in configs]
    if (
        configs[0] != configs[1]
        or len(set(masks[0])) != 1
        or masks[0][0] not in (1, 2, 4)
        or any(a & b for i, a in enumerate(masks[1]) for b in masks[1][:i])
    ):
        raise ValueError("Only core masks may differ. Use one shared core vs disjoint cores.")
    output.mkdir(parents=True)
    index = {
        "kind": "schedule_pairs",
        "schema_version": 1,
        "plans": frozen,
        "runner_sha256": digest(runner),
        "pairs": pairs,
        "runs": [],
    }
    for i in range(pairs):
        for arm in (i % 2, 1 - i % 2):
            plan = plans[arm]
            if digest(plan) != frozen[arm] or digest(runner) != index["runner_sha256"]:
                raise ValueError("Plan or runner changed during measurement.")
            result = output / f"{i + 1:02}-{arm}.json"
            subprocess.run([str(runner.resolve()), "schedule", str(plan), str(result)], check=True)
            record = json.loads(result.read_bytes())
            if record["kind"] != "schedule_run" or record["schedule_sha256"] != frozen[arm]:
                raise ValueError("Log did not match its plan.")
            index["runs"].append({"pair": i + 1, "arm": arm, "sha256": digest(result)})
    with (output / "index.json").open("x", encoding="utf-8") as out:
        json.dump(index, out, indent=2)
    print(output / "index.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("fleet", type=Path, help="Packages next to same.json and schedule.json")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument(
        "--archive", type=Path, help="Optional flat ZIP of the log files to import back into Studio"
    )
    args = parser.parse_args()
    archive = vars(args).pop("archive")
    if archive is not None and archive.exists():
        parser.error("Choose a new ZIP filename.")
    collect(**vars(args))
    if archive is not None:
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as dest:
            for file in sorted(args.output.glob("*.json")):
                dest.write(file, file.name)
        print(archive)


if __name__ == "__main__":
    main()
