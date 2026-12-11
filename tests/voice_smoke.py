"""Exercise the installed lab over HTTP using a real native binary."""

import argparse
import io
import json
import os
import struct
import threading
import wave
from pathlib import Path
from urllib.request import Request, urlopen

from rknn_bridge.lab_server import create_server


def recording(clipped):
    """One second of PCM16, optionally full-scale from 200 to 300 ms."""
    buf = io.BytesIO()
    normal = struct.pack("<hh", -4096, 4096)
    middle = struct.pack("<hh", -32768, 32767) if clipped else normal
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 16000, "NONE", "not compressed"))
        wav.writeframes(normal * 1600 + middle * 800 + normal * 5600)
    return buf.getvalue()


def check_lab(url):
    def api(route, data=None):
        req = Request(url + "/api/" + route)
        if isinstance(data, bytes):
            req.add_header("Content-Type", "audio/wav")
            req.data = data
        elif data is not None:
            req.add_header("Content-Type", "application/json")
            req.data = json.dumps(data).encode()
        with urlopen(req, timeout=15) as response:
            return json.load(response)

    def ask(question, **context):
        result = api("ask", {"question": question, **context})
        assert result["mode"] == "rules" and "fallback_reason" not in result
        assert result["answer_id"] and result["answer"] and result["actions"][0]["detail"]
        assert result["evidence"]
        return result

    health = api("health")
    assert health["probe_available"] and "model" not in health
    clean = api("analyze", recording(False))
    clipped = api("analyze", recording(True))
    for run in (clean, clipped):
        m = run["metrics"]
        assert m["sample_rate_hz"] == 16000 and m["frame_count"] == 50 and m["duration_ms"] == 1000
    assert clean["metrics"]["clipped_fraction"] == 0
    assert clean["metrics"]["clip_start_ms"] is None and clean["metrics"]["clip_end_ms"] is None
    assert clipped["metrics"]["clipped_fraction"] == 0.1
    assert (clipped["metrics"]["clip_start_ms"], clipped["metrics"]["clip_end_ms"]) == (200, 300)

    pair = {"audio_id": clean["audio_id"], "baseline_id": clipped["audio_id"]}
    diff = api("compare", pair)
    assert diff["comparable"] and diff["clipped_delta_pp"] == -10 and diff["rms_delta_db"] < 0
    first = ask("削波有变化吗？", **pair)
    assert diff["summary"] in first["answer"]
    followup = ask("下一步怎样复测？", previous_id=first["answer_id"], **pair)
    assert followup["answer_id"] != first["answer_id"]
    print("Audio: 200-300 ms, delta", diff["clipped_delta_pp"], "pp, follow-up OK")

    report = api("report/demo")
    assert report["overlap_rows"] == report["baseline_overlap_rows"] == 0
    outputs = {row["name"]: row for row in report["outputs"]}
    row = outputs["luma/result"]
    assert row["rmse_delta"] < 0 and row["worst_sample"] == 3
    assert outputs["edges"]["rmse_delta"] == 0
    analysis = ask("这个输出的误差达标吗？", report_id=report["report_id"], output=row["name"], max_rmse=0.05)
    assert "当前方案达标" in analysis["answer"] and "基线超限" in analysis["answer"]
    labels = [item["label"] for item in analysis["evidence"]]
    assert any(row["name"] in label for label in labels) and not any("edges" in label for label in labels)
    doc = api("ask", {"question": "削波如何处理"})
    assert doc["mode"] == "extractive" and doc["sources"][0]["title"] == "削波与峰值"
    print("Report:", row["name"], "RMSE delta", row["rmse_delta"], "offline answers OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    folder = parser.parse_args().build
    name = "rknn-audio-probe.exe" if os.name == "nt" else "rknn-audio-probe"
    binary = next(p for p in (folder / name, folder / "Release" / name) if p.is_file())
    # Ignore any configured Ollama model, including on developers' machines.
    with create_server(port=0, probe=binary.resolve(), model="") as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        try:
            check_lab(f"http://127.0.0.1:{httpd.server_port}")
        finally:
            httpd.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
