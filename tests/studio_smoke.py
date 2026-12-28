"""Exercise an installed wheel or unpacked desktop binary outside the checkout. Stdlib only."""

import argparse
import hashlib
import json
import os
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
import zlib
from contextlib import contextmanager
from pathlib import Path


def color_batch():
    """Four RGB inputs near rounding midpoints for the bundled brightness branch."""

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
    images = []
    for value in ((147, 225, 224), (117, 252, 236), (81, 233, 39), (103, 152, 144)):
        payload = (b"\0" + bytes(value) * 32) * 32
        images.append(
            b"\x89PNG\r\n\x1a\n" + header + chunk(b"IDAT", zlib.compress(payload)) + chunk(b"IEND", b"")
        )
    files = [{"name": f"sample{i}.png", "bytes": len(item)} for i, item in enumerate(images)]
    return json.dumps(dict(files=files, budget=0, threshold=3)).encode() + b"\n" + b"".join(images)


def wait_for_start(process):
    output = queue.Queue()

    def read():
        for line in process.stdout:
            output.put(line.rstrip())
        output.put(None)

    threading.Thread(target=read, daemon=True).start()
    notes = []
    while True:
        line = output.get(timeout=40)
        if line is None:
            raise RuntimeError("Startup failed\n" + "\n".join(notes))
        if line.startswith("http://127.0.0.1:"):
            return line
        notes.append(line)


def exercise(url, executable, temp, sdk, require_probe):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    session = ""

    def request(path, body=None, raw=False):
        headers = {"X-RKNN-Session": session, "Content-Type": "application/json"}
        if isinstance(body, bytes):
            headers["Content-Type"] = "application/octet-stream"
            data = body
        else:
            data = json.dumps(body).encode() if body is not None else None
        with client.open(urllib.request.Request(url + path, data, headers), timeout=60) as response:
            return response.read() if raw else json.load(response)

    def api(path, *args, **kwargs):
        return request("api/studio/" + path, *args, **kwargs)

    def run(*options):
        proc = subprocess.run(
            [executable, *options],
            encoding="utf8",
            cwd=temp,
            timeout=120,
            capture_output=True,
            env=dict(os.environ, PYTHONUTF8="1"),
        )
        if proc.returncode:
            raise RuntimeError(f"{options[0]} returned {proc.returncode}\n{proc.stderr[-1200:]}")
        return proc.stdout

    home = api("home")
    session = home["session"]
    assert not home["projects"] and home["workspace_id"]
    assert not require_probe or home["probe"]
    assert b"RKNN Bridge" in request("", raw=True) and b"studioHome" in request("lab", raw=True)
    for asset in (
        "studio.js",
        "workspace.js",
        "workspace.css",
        "processor.svg",
        "project.js",
        "samples.js",
        "config.js",
        "results.js",
        "ui.js",
        "work.css",
        "review.js",
        "edge.js",
        "fleet.js",
        "fieldwork.js",
        "trace.js",
        "showcase.js",
        "studio.css",
        "learning.js",
        "learning.css",
        "silicon.svg",
        "mark.svg",
    ):
        assert len(request(asset, raw=True)) > 50
    case = api("showcase")
    assert case["profile"]["p95_ms"] == 1.005363 and case["profile"]["calls"] == 768
    assert "RK3588" in api("jobs/showcase/files/summary.html", raw=True).decode()
    spatial = api("spatial")
    assert spatial["pair"]["output_elements"] == 4177952
    assert spatial["rebuild"]["device"]["profile"]["calls"] == 768
    assert len(api("spatial/files/spatial-replay.csv", raw=True).splitlines()) == 2049
    assert api("schedules/case")["pairs"]["timeouts"] == 706
    assert len(api("schedules/case/files/paired.csv", raw=True).splitlines()) == 6401
    replay = api("schedules/case/ask", {"question": "同核与分核交替复测有什么差异？"})
    assert "28/3200" in replay["proof"]["answer"]
    assert json.loads(run("doctor", "--json"))["version"] == home["version"]
    contrast = api("learning")
    assert contrast["benchmark"][0]["passed"] and not contrast["benchmark"][1]["passed"]
    assert json.loads(run("learn", "demo"))["live"] == contrast["live"]
    project = api("demo", {"kind": "image"})
    assert project["samples"] == 32
    route = "projects/" + project["id"]
    item = api(route)
    media = {
        "schema_version": 1,
        "kind": "image",
        "color": "RGB",
        "layout": "NCHW",
        "scale": 1,
        "mode": "letterbox",
        "pad": 114,
    }
    result = api(
        route + "/preview",
        {
            "id": item["samples"][0]["id"],
            "target": "rk3588",
            "shapes": {},
            "media": media,
            "revision": item["revision"],
        },
    )
    assert result["shape"] == [1, 3, 32, 32]
    attempts = (
        ("plan", "planned"),
        ("baseline", "baselined"),
        ("evaluate", "rejected"),
        ("tune", "confirmed"),
    )
    ids = {}
    for action, verdict in attempts if sdk else attempts[:2]:
        config = {"target": "rk3588", "mode": "ptq", "media": media, "validation": 8, "holdout": 8}
        if action in ("evaluate", "tune"):
            config["rmse"] = {"edges": 5, "luma/result": 0.05}
        request_data = {"action": action, "config": config, "revision": item["revision"]}
        if action == "plan":
            ready = api(route + "/preflight", request_data)
            assert ready["ready"] and ready["compilations"] == 0 and ready["dataset"]["unique"] == 32
            book = api(route + "/recipes", dict(request_data, op="save", name="本地示例", book=0))
            assert book["entries"][0]["config_sha256"] == ready["config_sha256"]
        row = api(route + "/jobs", request_data)
        ids[action] = row["id"]
        key = "jobs/" + row["id"]
        deadline = time.monotonic() + 240
        while row["status"] in {"running", "cancelling", "queued"}:
            if time.monotonic() > deadline:
                api(key + "/cancel", {})
                raise TimeoutError(action)
            time.sleep(0.25)
            row = api(key)
        assert row.get("verdict") == verdict, (row["status"], row.get("note"), row.get("log", "")[-1200:])
        assert bool(row.get("binary_bytes")) == (action == "tune")
        assert "实验摘要" in api(key + "/files/summary.html", raw=True).decode()
        summary = json.loads(api(key + "/files/summary.json", raw=True))
        assert summary["verdict"] == verdict and summary["example_model"] == "image"
        if action == "baseline":
            output = summary["baseline"]
            assert output["samples"] == 8 and output["provider"] == "CPUExecutionProvider"
            assert len(output["outputs"]) == 2 and output["outputs"][0]["distinct"] == 8
            assert "image_id" not in row["result"] and not summary.get("binary")
        assert api(key + "/trace/holdout/1")["image"]["width"] == 32
        question = "校准、验证、留出各有多少份？"
        proof = api(key + "/ask", {"question": question})["proof"]
        assert "校准 16" in proof["answer"]
        assert api(key + "/verify-answer", {"question": question, "proof": proof})["passed"]
        payload = api(key + "/files/bundle.zip", raw=True)
        bundle = temp / f"{action}.zip"
        bundle.write_bytes(payload)
        expected = hashlib.sha256(payload).hexdigest()
        verified = json.loads(
            run("verify-bundle", bundle, "--sha256", expected, "--extract", temp / action)
        )
        assert verified["passed"] and verified["external_hash_verified"] and verified["extracted"]
        print(action, verdict, verified["files"], row["result"].get("validation", {}).get("rmse", {}))
        if action == "baseline":
            report = api("workspace/check", {})
            assert report["ok"] and report["counts"]["recipes"] == 1
            saved = api("workspace/backup", {"confirm": "include-project-data"})
            archive = Path(api("workspace")["backups"][0]["path"])
            target = temp / "restored"
            check = json.loads(run("workspace", "restore", archive, "--sha256", saved["sha256"], "--output", target))
            assert check["verified"] and check["counts"] == report["counts"]
            assert json.loads(run("workspace", "check", "--workspace", target))["ok"]
        if action == "tune":
            study = temp / action / "study.json"
            assert len(api(key + "/files/audit.zip", raw=True)) > 1000
            run("review-study", study, "--require-confirmed")
            model = temp / "replay.rknn"
            run("replay", study.with_name("recommended.json"), "-o", model)
            assert model.stat().st_size > 0
    if sdk:
        diff = api("compare/" + ids["evaluate"] + "/" + ids["tune"])
        assert not diff["reasons"] and any(r["delta"] < 0 for r in diff["parts"]["validation"]["outputs"])
        key = "jobs/" + ids["tune"]
        row = api(key + "/ingest", color_batch())
        deadline = time.monotonic() + 120
        while row["status"] in {"running", "queued", "cancelling"} and time.monotonic() < deadline:
            time.sleep(0.3)
            row = api("jobs/" + row["id"])
        assert row.get("verdict") == "field_rejected", (
            row["status"],
            row["note"],
            row.get("log", "")[-600:],
        )
        batch = row["result"]["field"]
        assert batch["samples"] == len(batch["shifted"]) == 4
        assert batch["rmse"]["luma/result"] > 0.05 and api(key + "/edge")["blocked"]
        print("field", batch["batch"], row["verdict"], batch["rmse"])


@contextmanager
def smoke_workspace():
    # Windows can retain a child process's working directory briefly after exit.
    # Retry only sharing/access violations and still fail on a persistent leak.
    scratch = tempfile.TemporaryDirectory(prefix="Bridge smoke ")
    try:
        yield scratch.name
    finally:
        for attempt in range(8):
            try:
                scratch.cleanup()
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 7:
                    raise
                time.sleep(0.04 * 2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path, nargs="?", default=shutil.which("rknn-bridge"))
    parser.add_argument("--sdk", action="store_true", help="Also run actual prepared Toolkit2 images")
    parser.add_argument("--require-probe", action="store_true")
    args = parser.parse_args()
    if args.program is None:
        parser.error("Install rknn-bridge or specify its CLI path.")
    executable = str(args.program.resolve(strict=True))
    with smoke_workspace() as wd:
        temp = Path(wd)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("RKNN_")}
        env["PYTHONUTF8"] = "1"
        with subprocess.Popen(
            [executable, "studio", "--port", "0", "--workspace", str(temp / "本地项目")],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            env=env,
            cwd=wd,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as service:
            try:
                exercise(wait_for_start(service), executable, temp, args.sdk, args.require_probe)
            finally:
                service.terminate()
                service.wait(timeout=20)


if __name__ == "__main__":
    main()
