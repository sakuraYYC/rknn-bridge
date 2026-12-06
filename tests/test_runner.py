import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from rknn_bridge import runner
from rknn_bridge.profiles import get_profile


@pytest.fixture
def job(tmp_path):
    path = tmp_path / "model with spaces.onnx"
    path.write_bytes(b"source")
    profile = get_profile("rk3588")
    plan = {"family": profile.family, "version": profile.version, "target": "rk3588",
            "image": profile.image, "model": str(path), "inputs": []}
    return plan, tmp_path / "results with spaces" / "my model.rknn"


def volume_mounts(command):
    mounts = {}
    for index, arg in enumerate(command):
        if arg == "--volume":
            # Split from the right so a Windows drive letter stays in the source.
            source, destination, mode = command[index + 1].rsplit(":", 2)
            mounts[destination] = (Path(source), mode)
    return mounts


@pytest.mark.parametrize("target", ["rk3588", "rv1126"])
@pytest.mark.parametrize("cached", [True, False])
def test_builds_only_the_selected_missing_image(target, cached, monkeypatch):
    profile = get_profile(target)
    commands = []

    def docker(command, **kwargs):
        commands.append(command)
        if command[1] == "info":
            return subprocess.CompletedProcess(command, 0, stdout=b"linux\n")
        if command[1] == "image":
            return subprocess.CompletedProcess(command, 0 if cached else 1)
        assert kwargs == {"check": True, "stdout": runner.sys.stderr}
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(runner.subprocess, "run", docker)
    runner.ensure_image({"family": profile.family, "image": profile.image})
    assert commands[1] == ["docker", "image", "inspect", profile.image]
    if cached:
        assert len(commands) == 2
    else:
        assert commands[2:] == [["docker", "build", "--platform", "linux/amd64",
            "-t", profile.image, str(runner.PACKAGE / "environments" / profile.family)]]


def test_quantized_job_stages_samples_and_publishes_result(job, tmp_path, monkeypatch):
    plan, output = job
    # Different original files can share a basename; one sample can occur twice.
    a = tmp_path / "set A" / "photo.jpg"
    b = tmp_path / "set B" / "photo.jpg"
    for path, payload in [(a, b"first"), (b, b"second")]:
        path.parent.mkdir()
        path.write_bytes(payload)

    def docker(command, check, stdout):
        assert check and command[:3] == ["docker", "run", "--rm"]
        assert command[-5:] == ["--entrypoint", "python3", plan["image"],
                                "/bridge/worker.py", "/job/job.json"]
        mounts = volume_mounts(command)
        assert mounts["/input/model.onnx"] == (Path(plan["model"]), "ro")
        assert mounts["/bridge/worker.py"] == (runner.PACKAGE / "worker.py", "ro")
        folder, mode = mounts["/job"]
        assert mode == "ro"
        job_json = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        assert job_json["dataset"] == "/job/dataset.txt"
        assert job_json["model"] == "/input/model.onnx"
        assert job_json["output"] == "/out/model.rknn"
        assert job_json["version"] == plan["version"]
        assert (folder / "dataset.txt").read_bytes() == (
            b"/job/samples/00000000.jpg /job/samples/00000001.jpg\n"
            b"/job/samples/00000001.jpg /job/samples/00000000.jpg\n"
        )
        assert [p.read_bytes() for p in sorted((folder / "samples").iterdir())] == [
            b"first", b"second"]
        result_dir, mode = mounts["/out"]
        assert mode == "rw" and not output.exists()
        (result_dir / "model.rknn").write_bytes(b"compiled")

    ensure = Mock()
    monkeypatch.setattr(runner, "ensure_image", ensure)
    monkeypatch.setattr(runner.subprocess, "run", docker)
    assert runner.convert(plan, [[a, b], [b, a]], output) == output
    assert output.read_bytes() == b"compiled"
    assert list(output.parent.iterdir()) == [output]
    ensure.assert_called_once_with(plan)


def test_existing_destination_fails_before_image_build(job, monkeypatch):
    plan, output = job
    output.parent.mkdir()
    output.write_bytes(b"my model")
    ensure = Mock()
    monkeypatch.setattr(runner, "ensure_image", ensure)
    with pytest.raises(FileExistsError):
        runner.convert(plan, [], output)
    assert output.read_bytes() == b"my model"
    ensure.assert_not_called()


@pytest.mark.parametrize("scenario,exception", [
    ("sdk error", subprocess.CalledProcessError), ("missing", RuntimeError),
    ("empty", RuntimeError), ("concurrent result", FileExistsError),
])
def test_no_partial_or_overwritten_outputs(job, monkeypatch, scenario, exception):
    plan, output = job
    def docker(command, check, stdout):
        mounts = volume_mounts(command)
        folder = mounts["/job"][0]
        assert json.loads((folder / "job.json").read_text(encoding="utf-8"))["dataset"] is None
        assert not (folder / "dataset.txt").exists()
        artifact = mounts["/out"][0] / "model.rknn"
        if scenario != "missing":
            artifact.write_bytes(b"" if scenario == "empty" else b"worker result")
        if scenario == "sdk error":
            raise subprocess.CalledProcessError(1, command)
        if scenario == "concurrent result":
            output.write_bytes(b"other writer")

    monkeypatch.setattr(runner, "ensure_image", lambda _: None)
    monkeypatch.setattr(runner.subprocess, "run", docker)
    with pytest.raises(exception):
        runner.convert(plan, [], output)
    if scenario == "concurrent result":
        assert output.read_bytes() == b"other writer"
    else:
        assert not output.exists()
    assert not list(output.parent.glob(".rknn-*"))
