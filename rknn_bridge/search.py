"""Deterministic mixed-precision search. Shared by the SDK worker and offline review.

Only use the standard library here. The worker mounts this file without installing
the host package. Each group is a disjoint set of exact SDK layer names.
"""

from fractions import Fraction


MAX_BUDGET = 128
MAX_GROUPS = 512
STRATEGIES = ("sensitivity", "greedy")


def group_layers(layers, selectors, resolve):
    if not layers:
        raise ValueError("SDK 未返回可调的 INT8 层。")
    if selectors:
        groups = []
        used = set()
        for selector in selectors:
            matched = resolve([selector], layers)
            if used.intersection(matched):
                raise ValueError(f"候选组 {selector!r} 与其他组有重叠，请拆成互斥的分支。")
            groups.append({"name": selector, "layers": matched})
            used.update(matched)
    else:
        # Skip a shared parent such as '/model/' before looking for branches.
        names = sorted(set(layers))
        common = ""
        while "/" in names[0][len(common):]:
            prefix = names[0][:names[0].index("/", len(common)) + 1]
            if not all(name.startswith(prefix) for name in names):
                break
            common = prefix
        buckets = {}
        for name in names:
            head, sep, tail = name[len(common):].partition("/")
            prefix = common + head + "/" if sep and head and tail else name
            buckets.setdefault(prefix, []).append(name)
        groups = [{"name": names[0] if len(names) == 1 else prefix + "*", "layers": names}
                  for prefix, names in buckets.items()]
    if len(groups) > MAX_GROUPS:
        raise ValueError(f"自动分组超过 {MAX_GROUPS} 组，请通过 --group 指定候选范围。")
    return groups


def layer_names(groups, indices):
    return sorted(name for i in indices for name in groups[i]["layers"])


def measurements(trial, limits):
    for name, limit in limits["rmse"].items():
        yield "rmse", name, trial["rmse"][name], limit
    if limits.get("bytes") is not None:
        yield "bytes", None, trial["bytes"], limits["bytes"]
    if limits.get("fp16_groups") is not None:
        yield "fp16_groups", None, len(trial["groups"]), limits["fp16_groups"]


def violations(trial, limits):
    return [{"metric": metric, "output": name, "actual": value, "limit": limit}
            for metric, name, value, limit in measurements(trial, limits) if value > limit]


def _loss(trial, limits, baseline):
    # Use exact ratios for ordering only, including subnormal positive limits.
    # A zero threshold is strict. Normalize its violations by the PTQ error.
    gaps = []
    for _, name, value, limit in measurements(trial, limits):
        if value > limit:
            scale = limit or baseline["rmse"].get(name) or 1
            gaps.append((Fraction(value) - Fraction(limit)) / Fraction(scale))
    # At equal size break ties by relative errors. This total order respects
    # dominance and lets the compiler retain just the current best file.
    relative = sum(Fraction(v) / Fraction(baseline["rmse"][k] or 1) for k, v in trial["rmse"].items())
    return max(gaps, default=0), sum(gaps), trial["bytes"], relative, len(trial["groups"]), trial["id"]


def _influence(parent, single, baseline, limits):
    # A branch that increases RMSE in isolation can still matter in a pair.
    # Consider the magnitude of its effect on each still-failing output,
    # independent of sign. This is a priority for tests, never a pass criterion.
    if "error" in parent or "error" in single:
        return 0
    score = 0
    for name, bound in limits["rmse"].items():
        if parent["rmse"][name] > bound:
            initial = baseline["rmse"][name]
            score += abs(Fraction(single["rmse"][name]) - Fraction(initial)) / Fraction(max(bound, initial) or 1)
    return score


def next_groups(count, trials, limits, strategy="sensitivity"):
    """Screen individual branches, then expand promising, previously tried subsets."""
    if strategy not in STRATEGIES:
        raise ValueError("Unknown branch search strategy")
    if not trials:
        return []
    seen = {tuple(t["groups"]) for t in trials}
    cap = limits.get("fp16_groups")
    if cap == 0:
        return None
    for i in range(count):
        if (i,) not in seen:
            return [i]
    # Try successful parents before failed ones. A failed singleton need not
    # imply all combinations containing it will fail to compile.
    def key(t):
        return (1, t["id"]) if "error" in t else (0, *_loss(t, limits, trials[0]))

    parents = sorted(trials[1:], key=key)
    singles = [p for p in parents if len(p["groups"]) == 1]
    for parent in parents:
        if cap is not None and len(parent["groups"]) >= cap:
            continue
        options = []
        for single in singles:
            i = single["groups"][0]
            if i in parent["groups"]:
                continue
            child = tuple(sorted([*parent["groups"], i]))
            if child not in seen:
                if strategy == "greedy":
                    return list(child)
                options.append((child, single))
        if options:
            # max is stable, preserving the greedy order for tied/zero effects.
            best = max(options, key=lambda item: _influence(parent, item[1], trials[0], limits))
            return list(best[0])
    return None


def _dominates(a, b):
    if a["bytes"] > b["bytes"] or len(a["groups"]) > len(b["groups"]):
        return False
    better = a["bytes"] < b["bytes"] or len(a["groups"]) < len(b["groups"])
    for name, value in a["rmse"].items():
        if value > b["rmse"][name]:
            return False
        better |= value < b["rmse"][name]
    return better


def improves(trial, incumbent, baseline, limits):
    return not violations(trial, limits) and (
        incumbent is None or _loss(trial, limits, baseline) < _loss(incumbent, limits, baseline)
    )


def rank(trials, limits):
    """Return the smallest feasible nondominated artifact among measured trials."""
    good = [t for t in trials if "error" not in t]
    frontier = [t for t in good if not any(_dominates(other, t) for other in good)]
    nearest = min(frontier, key=lambda t: _loss(t, limits, trials[0]))
    failed = {t["id"]: violations(t, limits) for t in good}
    passed = [t["id"] for t in good if not failed[t["id"]]]
    return {
        "selected": nearest["id"] if passed else None,
        "closest": None if passed else nearest["id"],
        "frontier": [t["id"] for t in frontier],
        "feasible": passed,
        "violations": failed,
    }
