import pytest

from rknn_bridge.quantization import (
    apply_quantization,
    available_algorithms,
    available_dtypes,
    available_granularities,
    available_modes,
)


def plan(target="rk3588", samples=2):
    return {"target": target, "calibration_rows": samples}


@pytest.mark.parametrize(("samples", "mode"), [(0, "none"), (2, "ptq")])
def test_auto_preserves_vendor_defaults(samples, mode):
    assert apply_quantization(plan(samples=samples)) == {
        "target": "rk3588", "calibration_rows": samples, "quant_mode": mode
    }


def test_modern_quantization_forwards_explicit_config():
    result = apply_quantization(plan(), "ptq", "mmse", "layer", "w8a8")
    assert result["quantized_algorithm"] == "mmse"
    assert result["quantized_method"] == "layer"
    assert result["quantized_dtype"] == "w8a8"
    assert available_granularities("rv1126") == ()


def test_signed_fixed_point_limits_algorithms():
    assert "mmse" in available_algorithms("rv1126")
    assert "mmse" not in available_algorithms("rv1126", "dynamic_fixed_point-i8")
    result = apply_quantization(plan("rv1126"), "ptq", "moving_average",
                                dtype="dynamic_fixed_point-i8")
    assert result["quantized_dtype"] == "dynamic_fixed_point-i8"
    assert available_dtypes("rv1126", "hybrid") == (
        "asymmetric_affine-u8", "dynamic_fixed_point-i8"
    )


@pytest.mark.parametrize(("target", "samples", "mode", "kwargs"), [
    ("rk3588", 1, "none", {}),
    ("rv1126", 0, "ptq", {}),
    ("rk3588", 0, "hybrid", {}),
    ("rk3588", 0, "auto-hybrid", {}),
    ("rv1126", 1, "auto-hybrid", {}),
    ("rv1106b", 1, "auto-hybrid", {}),
    ("rv1106", 0, "auto", {}),
    ("rv1106b", 1, "hybrid", {}),
    ("rk3588", 0, "none", {"algorithm": "normal"}),
    ("rk3588", 1, "ptq", {"algorithm": "gdq"}),
    ("rk3588", 1, "ptq", {"granularity": "group32"}),
    ("rk3588", 1, "ptq", {"dtype": "dynamic_fixed_point-i8"}),
    ("rv1126", 1, "ptq", {"granularity": "channel"}),
    ("rv1126", 1, "ptq", {"dtype": "dynamic_fixed_point-i8", "algorithm": "mmse"}),
    ("rv1126", 1, "hybrid", {"dtype": "w8a8"}),
])
def test_rejects_conflicts_before_compiler_invocation(target, samples, mode, kwargs):
    original = plan(target, samples)
    with pytest.raises(ValueError):
        apply_quantization(original, mode, **kwargs)
    assert original == plan(target, samples)


def test_hybrid_routes_and_alias():
    assert "hybrid" in available_modes("rk3588s")
    assert "hybrid" in available_modes("rv1126")
    assert available_modes("rv1103") == ("ptq",)
    assert apply_quantization(plan(), "auto-hybrid")["quant_mode"] == "auto-hybrid"
