"""Make an SDK-free Windows folder and ZIP from a clean build environment."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "rknn_bridge"
EXTRA_PYTHON = (
    "worker.py",
    "sdk_tune.py",
    "sdk_llm.py",
    "sdk_evaluate.py",
    "search.py",
    "native_audio/probe_contract.py",
    "schedule_pairs.py",
)
NOTICE_PACKAGES = (
    "numpy",
    "onnx",
    "onnxruntime",
    "protobuf",
    "ml_dtypes",
    "pillow",
    "pypdf",
    "flatbuffers",
    "packaging",
    "typing_extensions",
    "pyinstaller",
)


def build_icon(path):
    image = Image.new("RGBA", (264, 264))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 263, 263), 72, "#103d36")
    for x, start, end in ((10, 21, 26), (16, 15, 30), (22, 12, 34), (28, 17, 27), (34, 21, 24)):
        draw.rounded_rectangle((x * 6 - 8, start * 6 - 8, x * 6 + 8, end * 6 + 8), 8, "#cefc85")
    image.save(path, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])


def notices(directory):
    output = directory / "notices"
    output.mkdir()
    python = Path(sys.base_prefix)
    license_file = next(
        path for path in (python / "LICENSE.txt", python / "LICENSE_PYTHON.txt") if path.is_file()
    )
    shutil.copyfile(license_file, output / "Python.txt")
    shutil.copyfile(ROOT / "LICENSE", directory / "LICENSE.txt")
    for name in NOTICE_PACKAGES:
        pkg = distribution(name)
        found = 0
        for item in pkg.files or ():
            if ".." in item.parts or not any(
                s in item.name.upper() for s in ("LICENSE", "COPYING", "NOTICE")
            ):
                continue
            raw = Path(item.locate())
            if raw.suffix in (".py", ".pyc") or not raw.is_file():
                continue
            target = output / f"{name}-{pkg.version}" / f"{found}-{item.name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw, target)
            found += 1
        if not found:
            raise RuntimeError(
                f"Missing packaged notice for {name}. Check the dependency before distribution."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--probe", type=Path, help="Optional CTest-verified x64 probe from this checkout")
    parser.add_argument(
        "--verify", action="store_true", help="Launch the newly archived program in a separate folder"
    )
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        parser.error("Use 64-bit Windows and a clean x64 CPython environment.")
    installed = distribution("rknn-bridge")
    version = installed.version
    # PyInstaller collects static files from the installed distribution. Refuse
    # to mix old scripts/assets with the source used for the worker mounts.
    for src in PACKAGE.rglob("*"):
        if not src.is_file() or "__pycache__" in src.parts or src.suffix in (".pyc", ".pyo"):
            continue
        rel = src.relative_to(ROOT)
        counterpart = Path(installed.locate_file(str(rel)))
        if not counterpart.is_file() or src.read_bytes().replace(
            b"\r\n", b"\n"
        ) != counterpart.read_bytes().replace(b"\r\n", b"\n"):
            raise RuntimeError(
                f"Install the wheel built from this checkout before packaging. Mismatch: {rel}"
            )
    name = f"rknn-bridge-{version}-windows-x64"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    desktop, archive = out / name, out / (name + ".zip")
    if desktop.exists() or archive.exists():
        parser.error("Output already exists. Choose an empty --out directory.")
    with tempfile.TemporaryDirectory(prefix="rknn-win-", dir=out) as scratch:
        temp = Path(scratch)
        logo = temp / "bridge.ico"
        build_icon(logo)
        command = [
            sys.executable,
            "-I",
            "-m",
            "PyInstaller",
            "--onedir",
            "--console",
            "--noupx",
            "--paths",
            str(ROOT),
            "--distpath",
            str(temp / "dist"),
            "--workpath",
            str(temp / "b"),
            "--specpath",
            str(temp),
            "--name",
            "rknn-bridge",
            "--icon",
            str(logo),
            "--exclude-module",
            "tkinter",
            "--exclude-module",
            "torch",
            "--exclude-module",
            "tensorflow",
            "--exclude-module",
            "onnx.backend.test",
            "--exclude-module",
            "onnx.test",
            "--collect-binaries",
            "onnxruntime",
            "--hidden-import",
            "onnxruntime",
            "--collect-data",
            "rknn_bridge",
        ]
        for rel in EXTRA_PYTHON:
            folder = (Path("rknn_bridge") / rel).parent
            command += ["--add-data", f"{PACKAGE / rel};{folder}"]
        # Recent wheels use delvewheel and load their own renamed runtime DLLs.
        for package in ("onnx", "ml_dtypes"):
            directory = Path(distribution(package).locate_file(package + ".libs"))
            if directory.is_dir():
                command += ["--add-binary", f"{directory};{directory.name}"]
        subprocess.run([*command, str(ROOT / "tools" / "desktop.py")], check=True, cwd=temp)
        built = temp / "dist" / "rknn-bridge"
        if args.probe:
            subprocess.run(
                [
                    sys.executable,
                    str(PACKAGE / "native_audio" / "probe_contract.py"),
                    str(args.probe.resolve()),
                ],
                check=True,
            )
            shutil.copyfile(args.probe, built / "rknn-audio-probe.exe")
        notices(built)
        shutil.copyfile(ROOT / "tools" / "windows-quickstart.txt", built / "START-HERE.txt")
        for file in built.rglob("*"):
            if file.suffix.lower() in {
                ".whl",
                ".onnx",
                ".gguf",
                ".safetensors",
                ".rknn",
                ".rkllm",
                ".npy",
            }:
                raise RuntimeError(f"Unexpected data in portable build: {file.name}")
        actual = subprocess.check_output([str(built / "rknn-bridge.exe"), "--version"], cwd=temp)
        if version.encode() not in actual:
            raise RuntimeError("The portable program version differs from the installed wheel.")
        with ZipFile(temp / archive.name, "x", compression=ZIP_DEFLATED, compresslevel=6) as dest:
            for item in sorted(built.rglob("*")):
                if item.is_file():
                    dest.write(item, name + "/" + item.relative_to(built).as_posix())
        if args.verify:
            with tempfile.TemporaryDirectory(prefix="Bridge QA ") as test_dir:
                # This archive was produced above from the current build.
                with ZipFile(temp / archive.name) as src:
                    src.extractall(test_dir)
                program = Path(test_dir) / name / "rknn-bridge.exe"
                flags = ["--require-probe"] if args.probe else []
                subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-X",
                        "utf8",
                        str(ROOT / "tests" / "studio_smoke.py"),
                        str(program),
                        *flags,
                    ],
                    cwd=test_dir,
                    check=True,
                )
        (temp / archive.name).rename(archive)
        built.rename(desktop)
    digest = sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(archive, digest)


if __name__ == "__main__":
    main()
