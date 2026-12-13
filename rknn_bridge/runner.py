"""Run exactly one pinned Rockchip SDK in a Linux container."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
_managed = ContextVar("managed_sdk", default=None)


@contextmanager
def managed_sdk(job_id, image, image_id):
    """Pin Studio to an already installed image. CLI conversion still allows first-use builds."""
    token = _managed.set((job_id, image, image_id))
    try:
        yield
    finally:
        _managed.reset(token)


class GraphImportError(RuntimeError):
    """The SDK failed to import/calibrate a source graph before evaluating any trial."""


def ensure_image(plan):
    policy = _managed.get()
    if policy:
        if policy[1] != plan["image"]:
            raise ValueError("任务计划与指定 SDK 镜像不一致。")
        return
    if not shutil.which("docker"):
        raise RuntimeError("转换需要 Docker CLI 和 Linux 容器引擎。inspect 和 plan 可直接使用。")
    engine = subprocess.run(["docker", "info", "--format", "{{.OSType}}"], capture_output=True)
    if engine.returncode or engine.stdout.strip() != b"linux":
        raise RuntimeError("无法连接 Linux Docker 引擎。请启动 Docker Desktop 或本地 dockerd，并检查 docker info。")
    cached = subprocess.run(["docker", "image", "inspect", plan["image"]], capture_output=True)
    if cached.returncode:
        print(f"首次使用，正在构建 {plan['image']} ...", file=sys.stderr)
        subprocess.run([
            "docker", "build", "--platform", "linux/amd64", "-t", plan["image"],
            str(PACKAGE / "environments" / plan["family"]),
        ], check=True, stdout=sys.stderr)


def stage_samples(rows, job_dir):
    if not rows:
        return None
    samples = job_dir / "samples"
    samples.mkdir()
    indexed = {}
    with (job_dir / "dataset.txt").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            translated = []
            for path in row:
                if path not in indexed:
                    name = f"{len(indexed):08d}{path.suffix}"
                    shutil.copyfile(path, samples / name)
                    indexed[path] = f"/job/samples/{name}"
                translated.append(indexed[path])
            stream.write(" ".join(translated) + "\n")
    return "/job/dataset.txt"


@contextmanager
def worker_result(plan, samples, parent, filename, *, validation_dir=None):
    ensure_image(plan)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".rknn-") as scratch:
        stage = Path(scratch)
        job_dir, result_dir = stage / "job", stage / "out"
        job_dir.mkdir()
        result_dir.mkdir()
        job = dict(plan, model="/input/model.onnx", output=f"/out/{filename}",
                   dataset=stage_samples(samples, job_dir))
        shares = [(plan["model"], "/input/model.onnx", "ro"),
                  (PACKAGE / "worker.py", "/bridge/worker.py", "ro"),
                  (job_dir, "/job", "ro"), (result_dir, "/out", "rw")]
        priority = job.pop("_priority", None)
        if priority is not None and plan.get("operation") == "tune":
            shares.extend([(priority / "in", "/priority/in", "rw"), (priority / "out", "/priority/out", "ro")])
            job["allow_priority"] = True
        if validation_dir is not None:
            if "partition" in plan:
                for component in ("full.onnx", "tail.onnx"):
                    shares.append((Path(plan["model"]).with_name(component), "/input/" + component, "ro"))
            if plan.get("original_model"):
                job["original_model"] = "/input/original.onnx"
                shares.append((plan["original_model"], job["original_model"], "ro"))
            job["validation_dataset"] = "/validation/validation.txt"
            shares.extend([(PACKAGE / "sdk_evaluate.py", "/bridge/sdk_evaluate.py", "ro"),
                           (validation_dir, "/validation", "ro")])
            if plan.get("operation") == "tune":
                shares.extend((PACKAGE / name, "/bridge/" + name, "ro")
                              for name in ("sdk_tune.py", "search.py"))
        (job_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
        command = ["docker", "run", "--rm", "--network", "none", "--platform", "linux/amd64",
                   "--workdir", "/tmp", "--env", "HOME=/tmp"]
        image = plan["image"]
        policy = _managed.get()
        if policy:
            job_id, _, image = policy
            command.extend(["--pull=never", "--name", "rknn-studio-" + job_id,
                            "--label", "rknn.studio.job=" + job_id])
        if os.name == "posix":
            command.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        for source, target, mode in shares:
            if os.name == "nt":
                # Docker Desktop expects a normal drive/UNC path, even if the
                # application itself uses an extended Win32 path internally.
                source = str(source)
                if source.startswith("\\\\?\\UNC\\"):
                    source = "\\\\" + source[8:]
                elif source.startswith("\\\\?\\"):
                    source = source[4:]
            command.extend(["--volume", f"{source}:{target}:{mode}"])
        command.extend(["--entrypoint", "python3", image,
                        "/bridge/worker.py", "/job/job.json"])
        try:
            subprocess.run(command, check=True, stdout=sys.stderr)
        except subprocess.CalledProcessError as exc:
            marker = result_dir / "import-failed"
            if plan.get("operation") == "tune" and marker.is_file() and marker.read_bytes() == b"pre-search":
                raise GraphImportError("SDK 无法导入原图或完成搜索前校准。") from exc
            raise
        artifact = result_dir / filename
        if artifact.is_symlink() or not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError("SDK 未生成有效的输出文件，请查看上方的编译日志。")
        yield artifact


def list_layers(plan, samples):
    with worker_result(dict(plan, operation="hybrid-list"), samples, None, "layers.json") as artifact:
        result = json.loads(artifact.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or not isinstance(result.get("layers"), list):
        raise RuntimeError("SDK 未返回可识别的混合量化层清单。")
    return result


def convert(plan, samples, output):
    output = Path(output).absolute()
    if output.suffix.lower() != ".rknn":
        raise ValueError("输出文件需要使用 .rknn 扩展名。")
    if os.path.lexists(output):
        raise FileExistsError(f"输出已存在，请选择其他文件名：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with worker_result(plan, samples, output.parent, "model.rknn") as artifact:
        # Publish a complete artifact without clobbering a concurrently created output.
        if os.name == "nt":
            artifact.rename(output)
        else:
            os.link(artifact, output)
    return output
