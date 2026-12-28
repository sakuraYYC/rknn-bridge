import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from rknn_bridge.dataset import choose_images, create_dataset


def manifest_images(manifest):
    return [manifest.parent / row for row in manifest.read_text().splitlines()]


def image_file(path, format="PNG", color=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 6), (color, 55, 88)).save(path, format=format)
    return path


def test_recursive_duplicate_sources_and_portable_names(tmp_path):
    folder = tmp_path / "开发 板"
    png = image_file(folder / "nested" / "图像 一.PNG")
    jpg = image_file(folder / "a image.png", "JPEG")
    bmp = image_file(folder / "输入.bmp", "BMP")
    shutil.copyfile(jpg, folder / "duplicate.jpg")
    (folder / "ignore.txt").write_text("description")
    manifest = create_dataset([folder, png, jpg], tmp_path / "结果 目录")
    assert manifest.name == "dataset.txt"
    images = manifest_images(manifest)
    assert {p.read_bytes() for p in images} == {p.read_bytes() for p in (png, jpg, bmp)}
    assert len(images) == 3
    assert {p.suffix for p in images} == {".png", ".jpg", ".bmp"}
    entries = manifest.read_text(encoding="ascii").splitlines()
    assert all(entry.startswith("images/") and len(entry.split()) == 1 for entry in entries)


def test_seeded_sampling_independent_of_input_order(tmp_path):
    files = [image_file(tmp_path / f"i{i}.png", color=i) for i in range(20)]

    def sample(order, name, seed):
        manifest = create_dataset(order, tmp_path / name, limit=4, seed=seed)
        return [p.read_bytes() for p in manifest_images(manifest)]

    selected = sample(files, "first", 42)
    assert len(selected) == 4
    assert selected == sample(reversed(files), "second", 42)
    assert selected != sample(files, "third", 0)


def test_existing_or_bad_input_leaves_no_partial_dataset(tmp_path):
    good = image_file(tmp_path / "picture.jpg", "JPEG")
    output = tmp_path / "output"
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(good.read_bytes()[:100])
    with pytest.raises(ValueError, match="无法解码"):
        create_dataset([good, bad], output)
    assert not output.exists()
    assert not list(tmp_path.glob(".rknn-dataset-*"))
    gif = image_file(tmp_path / "renamed.png", "GIF")
    with pytest.raises(ValueError, match="GIF"):
        create_dataset([gif], output)
    output.mkdir()
    with pytest.raises(FileExistsError):
        create_dataset([good], output)
    assert list(output.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows MAX_PATH regression")
def test_staging_longer_than_windows_path_limit(tmp_path):
    # The final calibration image fits in MAX_PATH, but the staging UUID does not.
    if len(str(tmp_path)) > 230:
        pytest.skip("The test needs a parent short enough for ordinary published paths")
    padding = 224 - len(str(tmp_path)) - 1
    folder = tmp_path / ("p" * padding) if padding > 0 else tmp_path
    folder.mkdir(exist_ok=True)
    image = image_file(folder / "a.png")
    dataset = create_dataset(image, folder / "out")
    copied, = manifest_images(dataset)
    assert len(str(copied)) < 260
    assert copied.read_bytes() == image.read_bytes()
    assert not list(folder.glob(".rknn-dataset-*"))


def test_empty_and_missing_sources(tmp_path):
    with pytest.raises(ValueError, match="没有找到"):
        create_dataset([tmp_path], tmp_path / "out")
    with pytest.raises(ValueError, match="不存在"):
        create_dataset([tmp_path / "missing.png"], tmp_path / "out")
    with pytest.raises(ValueError, match="正整数"):
        create_dataset([], tmp_path / "out", limit=0)


@pytest.mark.skipif(os.name != "nt", reason="Windows directory rename behavior")
@pytest.mark.parametrize("sustained", [False, True])
def test_publish_retries_transient_windows_lock(tmp_path, monkeypatch, sustained):
    src = image_file(tmp_path / "source.png")
    dest = tmp_path / "result"
    from time import sleep

    original = Path.rename
    attempts, delays, collisions = [], [], []

    def rename(path, target):
        if target == dest:
            attempts.append(path)
            if sustained or len(attempts) == 1:
                raise OSError(13, "access denied", str(path), 5)
        try:
            return original(path, target)
        except PermissionError as exc:
            if target == dest and exc.winerror in (5, 32, 33):
                collisions.append(exc.winerror)
            raise

    def pause(delay):
        delays.append(delay)
        # A real scanner can hold the source independently of the injected error.
        if not sustained:
            sleep(delay)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr("rknn_bridge.dataset.time.sleep", pause)
    if sustained:
        with pytest.raises(PermissionError):
            create_dataset(src, dest)
        assert not dest.exists() and not list(tmp_path.glob(".rknn-dataset-*"))
        assert len(attempts) == 5
    else:
        assert create_dataset(src, dest).is_file()
        assert len(attempts) == 2 + len(collisions)
    assert delays == [0.025 * 2**i for i in range(len(attempts) - 1)]


def test_concurrent_publish_only_one_wins(tmp_path):
    src = image_file(tmp_path / "src.png")
    barrier = threading.Barrier(2)
    output = tmp_path / "result"

    def generate():
        barrier.wait(timeout=10)
        try:
            return create_dataset([src], output)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [task.result() for task in [executor.submit(generate), executor.submit(generate)]]
    assert results.count(None) == 1
    manifest = output / "dataset.txt"
    assert manifest_images(manifest)[0].read_bytes() == src.read_bytes()


def test_picker_cancel_releases_window():
    pytest.importorskip("tkinter")
    with patch("tkinter.Tk") as window, patch("tkinter.filedialog.askopenfilenames", return_value=()):
        assert choose_images() == []
    window.return_value.destroy.assert_called_once()


def test_disjoint_unique_holdout_with_limit_and_seed(tmp_path):
    source = tmp_path / "photos"
    for i in range(10):
        p = image_file(source / f"photo{i}.png", color=i)
        shutil.copyfile(p, source / f"duplicate{i}.png")

    def split(name):
        manifest = create_dataset(source, tmp_path / name, limit=4, seed=37, validation_count=3)
        return tuple([p.read_bytes() for p in manifest_images(path)]
                     for path in (manifest, manifest.with_name("validation.txt")))

    calibration, validation = split("a")
    assert len(set(calibration)) == 4 and len(set(validation)) == 3
    assert not set(calibration).intersection(validation)
    assert split("b") == (calibration, validation)


def test_holdout_reserves_one_calibration_sample(tmp_path):
    source = tmp_path / "photos"
    original = image_file(source / "original.png")
    shutil.copyfile(original, source / "copy.png")
    with pytest.raises(ValueError, match="至少一张"):
        create_dataset(source, tmp_path / "output", validation_count=1)
    assert not (tmp_path / "output").exists()
    image_file(source / "second.png", color=5)
    manifest = create_dataset(source, tmp_path / "output", validation_count=1, limit=10)
    assert len(manifest_images(manifest)) == 1
    assert len(manifest_images(manifest.with_name("validation.txt"))) == 1
