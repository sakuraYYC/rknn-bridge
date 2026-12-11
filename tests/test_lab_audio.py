import pytest

from rknn_bridge.lab_audio import clean_metrics, compare_audio


BASE = {"duration_ms": 1000, "sample_rate_hz": 16000, "rms_dbfs": -12, "peak_dbfs": 0,
        "clipped_fraction": 0.05, "active_frame_fraction": 0.7}


def test_old_probe_deltas_and_reduced_volume():
    current = dict(BASE, rms_dbfs=-16, peak_dbfs=-3, clipped_fraction=0, active_frame_fraction=0.65)
    result = compare_audio(current, BASE)
    assert result["comparable"] and result["same_rate"] and result["same_duration"]
    assert result["rms_delta_db"] == -4 and result["peak_delta_db"] == -3
    assert result["clipped_delta_pp"] == pytest.approx(-5)
    assert result["active_delta_pp"] == pytest.approx(-5)
    assert "无法恢复" in result["summary"]
    assert "上升" in compare_audio(BASE, current)["summary"]


def test_silence_cannot_be_an_improvement():
    silent = dict(BASE, clipped_fraction=0, active_frame_fraction=0, rms_dbfs=-120, peak_dbfs=-120,
                  clip_start_ms=None, clip_end_ms=None)
    assert "电平过低" in compare_audio(silent, BASE)["summary"]


@pytest.mark.parametrize("change", [{"duration_ms": 999}, {"sample_rate_hz": 48000},
                                    {"duration_ms": 500, "sample_rate_hz": 8000}])
def test_different_formats_are_identified(change):
    result = compare_audio(dict(BASE, **change), BASE)
    assert not result["comparable"] and "复测" in result["summary"]
    assert result["same_rate"] == ("sample_rate_hz" not in change)
    assert result["same_duration"] == ("duration_ms" not in change)


def test_only_probe_evidence_is_kept():
    recording = dict(BASE, clip_start_ms=0, clip_end_ms=1000, filename="do not share", notes="ignored")
    assert clean_metrics(recording) == dict(BASE, clip_start_ms=0, clip_end_ms=1000)


@pytest.mark.parametrize("change", [{"rms_dbfs": float("nan")}, {"peak_dbfs": float("inf")},
                                    {"clipped_fraction": True}, {"sample_rate_hz": 8000.5},
                                    {"duration_ms": 0}, {"active_frame_fraction": 1.01},
                                    {"clip_start_ms": 500}, {"clip_start_ms": 100, "clip_end_ms": 90},
                                    {"clip_start_ms": 0, "clip_end_ms": 1001}, {"peak_dbfs": -15}])
def test_invalid_metrics_fail_closed(change):
    with pytest.raises(ValueError):
        compare_audio(BASE, dict(BASE, **change))
