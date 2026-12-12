"""Run a bounded sweep in one isolated Toolkit2 process with one hybrid calibration."""

import json
import shutil
import tempfile
import time
from pathlib import Path

if __package__:
    from . import search, worker
else:
    import search
    import worker


def run_search(job, config, sdk_class, scratch, staged):
    prepared = worker.hybrid_files(job["family"], scratch)
    spec = job["search"]
    groups = search.group_layers(prepared[-1], spec["groups"], worker.resolve_layers)
    trials = []
    best = None
    for number in range(spec["attempts"]):
        indices = search.next_groups(len(groups), trials, spec["limits"], spec.get("strategy", "sensitivity"))
        if indices is None:
            break
        trial = {"id": f"T{number:02d}", "groups": indices}
        print(f"[rknn-bridge] {trial['id']} / {spec['attempts']} groups={indices}", flush=True)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            path = Path(tmp) / "trial.json"
            artifact = path.with_suffix(".rknn")
            plan = dict(job, operation="trial", output=str(path))
            try:
                if indices:
                    plan["hybrid_layers"] = search.layer_names(groups, indices)
                    plan["quant_mode"] = "hybrid"
                    # Every trial gets a fresh SDK instance. stage_hybrid replaces
                    # the entire precision override map, never appending to it.
                    worker.stage_hybrid(plan, config, sdk_class, scratch, path, prepared)
                else:
                    worker.convert(plan)
                metrics = json.loads(path.read_text(encoding="utf-8"))
                trial.update(bytes=artifact.stat().st_size, metrics=metrics,
                             rmse={v["name"]: v["rmse"] for v in metrics["outputs"]})
            except (RuntimeError, ValueError) as exc:
                if not indices:
                    raise
                # A branch rejected by the SDK still consumes one attempt.
                # Keep SDK messages in local logs, never in the shared report.
                print(f"[rknn-bridge] {trial['id']} failed: {exc}", flush=True)
                trial["error"] = type(exc).__name__
            trial["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
            trials.append(trial)
            if "error" not in trial and search.improves(trial, best, trials[0], spec["limits"]):
                best = trial
                if not spec["confirm"]:
                    # Only the leader survives the per-trial temporary directory.
                    shutil.copyfile(artifact, Path(job["output"]).with_suffix(".rknn"))
    result = {"groups": groups, "trials": trials, "selected": best and best["id"]}
    staged.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
