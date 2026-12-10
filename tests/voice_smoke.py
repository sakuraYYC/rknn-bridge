"""Exercise the installed lab over HTTP using a real native binary."""

import argparse
import json
import os
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from rknn_bridge.lab_server import create_server
from rknn_bridge.voice_demo import create_voice_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    folder = parser.parse_args().build
    name = "rknn-audio-probe.exe" if os.name == "nt" else "rknn-audio-probe"
    binary = next(p for p in (folder / name, folder / "Release" / name) if p.is_file())
    with TemporaryDirectory() as scratch, create_server(port=0, probe=binary.resolve()) as httpd:
        inputs = create_voice_demo(Path(scratch) / "samples").parent
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_port}"
            for recording, clipped in (("tone-1.wav", False), ("tone-5.wav", True)):
                req = Request(url + "/api/analyze", data=(inputs / recording).read_bytes(),
                              headers={"Content-Type": "audio/wav"})
                with urlopen(req, timeout=15) as response:
                    data = json.load(response)
                metrics = data["metrics"]
                assert metrics["frame_count"] == 50 and metrics["duration_ms"] == 1000
                assert (metrics["clipped_fraction"] >= .01) == clipped
                print(recording, metrics["sample_rate_hz"], metrics["rms_dbfs"], metrics["clipped_fraction"])
            req = Request(url + "/api/ask", data=json.dumps({"question": "削波如何处理"}).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=40) as response:
                assert json.load(response)["sources"][0]["title"] == "削波与峰值"
        finally:
            httpd.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
