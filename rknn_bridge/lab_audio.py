"""Validate the probe fields used by the lab, then compare two recordings."""

_MAX_MS = 16 * 1024 * 1024 / 2 / 8000 * 1000  # Native file limit at minimum sample rate.
_LIMITS = {
    "duration_ms": (0, _MAX_MS),
    "sample_rate_hz": (8000, 192000),
    "rms_dbfs": (-120, 0),
    "peak_dbfs": (-120, 0),
    "clipped_fraction": (0, 1),
    "active_frame_fraction": (0, 1),
}


def clean_metrics(metrics):
    """Keep only bounded numeric evidence. Older probes omit clip positions."""
    if not isinstance(metrics, dict):
        raise ValueError("录音指标需要是 JSON 对象。")
    clean = {}
    for key, (low, high) in _LIMITS.items():
        value = metrics.get(key)
        if type(value) not in (float, int) or not low <= value <= high:
            raise ValueError(f"录音指标 {key} 缺失或超出范围。")
        clean[key] = value
    if type(clean["sample_rate_hz"]) is not int or not clean["duration_ms"]:
        raise ValueError("采样率必须为整数，录音时长必须为正。")
    if clean["rms_dbfs"] > clean["peak_dbfs"]:
        raise ValueError("录音 RMS 超过峰值。")
    start, end = metrics.get("clip_start_ms"), metrics.get("clip_end_ms")
    if start is not None or end is not None:
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end <= clean["duration_ms"] or not clean["clipped_fraction"]):
            raise ValueError("首末满幅样点的时间与录音指标不匹配。")
        clean.update(clip_start_ms=start, clip_end_ms=end)
    return clean


def _summary(current, baseline, same_rate, same_duration):
    if not same_rate or not same_duration:
        mismatches = []
        if not same_rate:
            mismatches.append("采样率")
        if not same_duration:
            mismatches.append("时长")
        return "两段录音的" + "和".join(mismatches) + "不同。请用相同采样率和等长片段复测。"
    if current["rms_dbfs"] < -40 or current["active_frame_fraction"] == 0:
        return "当前录音电平过低或没有活动帧。请先确认录到了目标声音，再比较满幅占比。"
    if current["clipped_fraction"] > baseline["clipped_fraction"]:
        return "满幅样点占比上升。建议降低采集增益后重录相同内容，再对照波形。"
    if current["clipped_fraction"] < baseline["clipped_fraction"]:
        return "满幅样点占比下降。请核对采集增益并试听同一段内容，事后调低音量无法恢复丢失的波峰。"
    return "满幅样点占比未变。请对照活动帧和 RMS，并试听相同内容。"


def compare_audio(current, baseline):
    """Deltas are current minus baseline; proportions are reported in percentage points."""
    current, baseline = clean_metrics(current), clean_metrics(baseline)
    same_rate = current["sample_rate_hz"] == baseline["sample_rate_hz"]
    same_duration = current["duration_ms"] == baseline["duration_ms"]
    return {
        "rms_delta_db": current["rms_dbfs"] - baseline["rms_dbfs"],
        "peak_delta_db": current["peak_dbfs"] - baseline["peak_dbfs"],
        "clipped_delta_pp": 100 * (current["clipped_fraction"] - baseline["clipped_fraction"]),
        "active_delta_pp": 100 * (current["active_frame_fraction"] - baseline["active_frame_fraction"]),
        "same_rate": same_rate,
        "same_duration": same_duration,
        "comparable": same_rate and same_duration,
        "summary": _summary(current, baseline, same_rate, same_duration),
    }
