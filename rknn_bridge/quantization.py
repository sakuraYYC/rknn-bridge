"""Quantization choices supported by the pinned compilers and this converter."""

from .profiles import INT8_ONLY, canonical_target, get_profile


# Targets that exported the two-stage per-layer smoke model with the pinned SDK.
_HYBRID_TARGETS = {
    "rk1806", "rk1808", "rk3399pro", "rv1109", "rv1126",
    "rk3562", "rk3566", "rk3568", "rk3576", "rk3588", "rv1126b",
}
_LEGACY_UNSIGNED = "asymmetric_affine-u8"
_LEGACY_SIGNED = "dynamic_fixed_point-i8"


def available_modes(target):
    target = canonical_target(target)
    get_profile(target)
    if target in INT8_ONLY:
        return ("ptq",)
    if target in _HYBRID_TARGETS:
        if get_profile(target).family == "toolkit2":
            return ("none", "ptq", "hybrid", "auto-hybrid")
        return ("none", "ptq", "hybrid")
    return ("none", "ptq")


def available_dtypes(target, mode="ptq"):
    if mode == "none":
        return ()
    if get_profile(target).family == "toolkit2":
        return ("w8a8",)
    return (_LEGACY_UNSIGNED, _LEGACY_SIGNED)


def available_algorithms(target, dtype=None):
    if get_profile(target).family == "toolkit2":
        return ("normal", "mmse", "kl_divergence")
    if dtype == _LEGACY_SIGNED:
        return ("normal", "kl_divergence", "moving_average")
    return ("normal", "mmse", "kl_divergence", "moving_average")


def available_granularities(target):
    if get_profile(target).family == "toolkit2":
        return ("channel", "layer")
    return ()


def apply_quantization(plan, mode="auto", algorithm=None, granularity=None, dtype=None):
    """Resolve automatic mode and add only explicit SDK config overrides."""
    target = canonical_target(plan["target"])
    has_dataset = plan["calibration_rows"] > 0
    if mode == "auto":
        mode = "ptq" if has_dataset else "none"
    if mode not in available_modes(target):
        choices = ", ".join(available_modes(target))
        raise ValueError(f"{target} 不支持当前量化模式 {mode!r}。可选模式为 {choices}。")
    if mode == "none":
        if has_dataset or any(x is not None for x in (dtype, algorithm, granularity)):
            raise ValueError("none 模式不能同时指定校准清单、量化数据类型、算法或粒度。")
    elif not has_dataset:
        raise ValueError(f"{mode} 模式需要通过 --dataset 提供代表性样本校准清单。")

    options = (
        ("quantized_dtype", "数据类型", dtype, available_dtypes(target, mode)),
        ("quantized_algorithm", "算法", algorithm, available_algorithms(target, dtype)),
        ("quantized_method", "粒度", granularity, available_granularities(target)),
    )
    for _, label, value, choices in options:
        if value is not None and value not in choices:
            hint = f"可选值为 {', '.join(choices)}。" if choices else "此工具包未提供该选项。"
            raise ValueError(f"{target} 当前配置不支持量化{label} {value!r}。{hint}")

    plan["quant_mode"] = mode
    for key, _, value, _ in options:
        if value is None:
            plan.pop(key, None)
        else:
            plan[key] = value
    return plan
