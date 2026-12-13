"""Prospective, budget-matched SDK comparison. Run after freezing an accepted adapter."""

import argparse
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from rknn_bridge.json_input import read_json
from rknn_bridge.learning import guide, portable, samples
from rknn_bridge.learning.pool import Pool
from rknn_bridge.learning.registry import Registry
from rknn_bridge.learning.store import Store
from rknn_bridge.recipe import write_json_new
from rknn_bridge.study import validate_study
from rknn_bridge.tuning import tune

from .learning_sweep import measure


def summarize(raw):
    study = validate_study(raw)
    trial = study["trials"][-1]
    if len(study["trials"]) != 1 + len(study["groups"]) + 1 or len(trial["groups"]) != 2:
        raise ValueError("This graph did not reach exactly one measured pair.")
    example = next(e for e in samples.pairs(samples.observation(study)) if list(e.pair) == trial["groups"])
    if example.label is None:
        raise ValueError("Unmeasured combination.")
    return {
        "pair": trial["groups"],
        "hit": example.label,
        "rmse": trial["rmse"]["scores"],
        "gain": example.gain,
        "best_rmse": min(t["rmse"]["scores"] for t in study["trials"] if "error" not in t),
    }


def compare(store, version, folder, seed, pool):
    budget = (3, 4, 5, 4)[seed % 4] + 2  # PTQ, every singleton, exactly one pair
    start = time.monotonic()
    control = measure(folder, seed, budget)
    midpoint = time.monotonic()
    guided = tune(
        folder / "ptq.json",
        folder / "validation.txt",
        folder / "guided",
        budget=budget,
        max_rmse=["scores=0.01"],
        max_fp16_groups=2,
        learning_store=store,
        learning_pool=pool,
    )
    end = time.monotonic()
    if guided.get("guidance", {}).get("version") != version:
        raise ValueError("Active version changed or inference unavailable. Comparison aborted.")
    observed = []
    for study in (control, guided):
        data = samples.observation(study)
        data["trials"].pop()
        observed.append(data)
    if observed[0] != observed[1]:
        raise ValueError("Different PTQ or singleton results. Comparison aborted.")
    if guide.outcome(guided)["default"] != control["trials"][-1]["groups"]:
        raise ValueError("The recorded sensitivity control is inconsistent.")
    if guided["model_sha256"] in {v["model"] for p in store.read()["dataset"].values() for v in p.values()}:
        raise ValueError("These probes are in the learning corpus. Use new seeds.")
    return {
        "seed": seed,
        "budget": budget,
        "control": summarize(control),
        "guided": summarize(guided),
        "seconds": [round(midpoint - start, 3), round(end - midpoint, 3)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--base", help="Registered model ID, default is the selected bank")
    parser.add_argument("--version", help="Pin an accepted candidate without switching the deployed model")
    parser.add_argument("--start", type=int, default=404)
    parser.add_argument("--count", type=int, default=28)
    parser.add_argument("--reuse", action="store_true", help="Reuse one verified server like Studio")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    store = Registry(args.store).store(args.base)
    if not (args.version or store.current()) or args.start < 0 or not 1 <= args.count <= 256:
        parser.error("Choose an active adapter, a nonnegative seed and 1..256 graphs.")
    with tempfile.TemporaryDirectory(prefix="bridge-compare-") as tmp:
        bank = Path(tmp) / "frozen"
        portable.export(store, bank, args.version)
        run(args, Store(bank, store.binding))


def run(args, store):
    args.output.mkdir(parents=True)
    version, _, digest = store.current()
    write_json_new(
        args.output / "plan.json",
        {
            "version": version,
            "model": store.spec.record(),
            "adapter_sha256": digest,
            "first_seed": args.start,
            "count": args.count,
            "reuse": args.reuse,
        },
    )
    results = []
    pool = Pool(45 if args.reuse else 0)
    with ExitStack() as stack:
        stack.callback(pool.release)
        for seed in range(args.start, args.start + args.count):
            probe = args.output / f"probe-{seed:04d}"
            row = compare(store, version, probe, seed, pool)
            results.append(row)
            write_json_new(probe / "comparison.json", row)
            print(seed, row["control"]["hit"], row["guided"]["hit"], flush=True)
    totals = {arm: sum(r[arm]["hit"] for r in results) for arm in ("control", "guided")}
    write_json_new(
        args.output / "result.json",
        {
            "plan": read_json(args.output / "plan.json"),
            "hits": totals,
            "rows": results,
            "loads": pool.loads,
        },
    )
    print(totals, "loads", pool.loads)


if __name__ == "__main__":
    main()
