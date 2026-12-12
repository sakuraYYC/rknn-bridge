"""Entry point for the Windows folder build. The regular wheel uses the existing CLI."""

import http.client
import json
import multiprocessing
import os
import sys
import webbrowser
from pathlib import Path


def existing():
    """Do not open an unrelated process which happens to use the default port."""
    from rknn_bridge.json_input import canonical_digest
    from rknn_bridge.studio.files import default_workspace

    directory = (
        Path(os.environ.get("RKNN_STUDIO_WORKSPACE") or default_workspace()).expanduser().resolve()
    )
    client = http.client.HTTPConnection("127.0.0.1", 8766, timeout=1.5)
    try:
        client.request("GET", "/api/studio/home")
        response = client.getresponse()
        if response.status != 200:
            return False
        data = json.loads(response.read(4 * 1024 * 1024))
        return (
            isinstance(data, dict)
            and isinstance(data.get("session"), str)
            and data.get("targets")
            and data.get("workspace_id") == canonical_digest(str(directory))[:16]
        )
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        client.close()


def main():
    multiprocessing.freeze_support()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:2] == ["--studio-worker"]:
        if len(sys.argv) != 5 or os.environ.get("RKNN_STUDIO_SUPERVISED") != sys.argv[-1]:
            return 2
        from rknn_bridge.studio.worker import main as worker

        return worker(sys.argv[2:])

    from rknn_bridge.cli import run

    desktop = len(sys.argv) == 1
    if desktop:
        if existing():
            webbrowser.open("http://127.0.0.1:8766/")
            return 0
        sys.argv.extend(["studio", "--open"])
    if sys.argv[1] == "studio" and "--probe" not in sys.argv:
        probe = Path(sys.executable).with_name("rknn-audio-probe.exe")
        if probe.is_file():
            sys.argv.extend(["--probe", str(probe)])
    status = run()
    if desktop and status and status != 130 and sys.stdin.isatty():
        input("按回车键关闭此窗口。")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
