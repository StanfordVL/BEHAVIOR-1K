"""Check the scalar material cache across Newton rebuilds and edits to the underlying files."""

import functools
import os

import pytest
from PIL import Image, ImageStat

from omnigibson.physics_backends import newton_visuals as visuals


@pytest.fixture
def cache(monkeypatch):
    original = visuals._cached_texture_mean_luminance
    isolated = functools.lru_cache(**original.cache_parameters())(original.__wrapped__)
    monkeypatch.setattr(visuals, "_cached_texture_mean_luminance", isolated)
    return isolated


def test_full_house_reuses_only_scalar_means(cache, tmp_path):
    # The cook_hot_dogs scene visits 862 different maps before adding the robot and rebuilding in the same order.
    paths = [tmp_path / f"{i}.png" for i in range(862)]
    image = Image.new("RGB", (2, 1), (50, 100, 120))
    image.putpixel((1, 0), (233, 41, 10))
    expected = ImageStat.Stat(image.convert("L")).mean[0] / 255.0
    image.save(paths[0])
    raw = paths[0].read_bytes()
    for path in paths[1:]:
        path.write_bytes(raw)
    for _ in range(2):
        for path in paths:
            assert visuals._texture_mean_luminance(str(path)) == expected
    assert cache.cache_info().misses == len(paths)
    assert cache.cache_info().hits == len(paths)
    assert cache.cache_info().maxsize is not None


def test_same_path_tracks_edits_and_replacement(cache, tmp_path):
    path = tmp_path / "metalness.bmp"
    Image.new("L", (2, 2), 23).save(path)
    assert visuals._texture_mean_luminance(str(path)) == 23 / 255
    old = path.stat()
    Image.new("L", (2, 2), 120).save(path)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 2_000_000_000))
    assert visuals._texture_mean_luminance(str(path)) == 120 / 255
    old = path.stat()
    replacement = tmp_path / "replacement.bmp"
    Image.new("L", (2, 2), 91).save(replacement)
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    replacement.replace(path)
    assert visuals._texture_mean_luminance(str(path)) == 91 / 255
    assert cache.cache_info().misses == 3


def test_recycled_file_metadata_and_snapshot_lifetime(cache, tmp_path, monkeypatch):
    path = tmp_path / "same-size.bmp"
    Image.new("L", (1, 1), 51).save(path)
    original = path.stat()
    stat = os.stat
    buffers = []

    def inspect_snapshot(name, snapshot):
        buffers.append(snapshot.buffer)
        return cache(name, snapshot)

    monkeypatch.setattr(visuals, "_cached_texture_mean_luminance", inspect_snapshot)
    monkeypatch.setattr(os, "stat", lambda p, *a, **kw: original if p == path else stat(p, *a, **kw))
    assert visuals._texture_mean_luminance(path) == 51 / 255
    assert visuals._texture_mean_luminance(path) == 51 / 255
    Image.new("L", (1, 1), 12).save(path)
    assert visuals._texture_mean_luminance(path) == 12 / 255
    path.write_bytes(b"invalid")
    with pytest.raises(OSError):
        visuals._texture_mean_luminance(path)
    assert cache.cache_info().hits == 1
    assert cache.cache_info().currsize == 2
    assert len(buffers) == 4 and all(buffer.closed for buffer in buffers)


def test_missing_or_broken_map_preserves_material_fallback(cache, tmp_path, monkeypatch):
    path = tmp_path / "metalness.png"
    Image.new("L", (1, 1), 51).save(path)
    monkeypatch.setattr(visuals, "_bound_vray_texture_paths", lambda prim: {"metalness": str(path)})
    props = {"texture": "albedo.png"}
    assert visuals._with_vray_reflection(props, None)["metallic"] == 51 / 255
    path.unlink()
    assert visuals._with_vray_reflection(props, None) is props
    path.write_bytes(b"invalid image")
    assert visuals._with_vray_reflection(props, None) is props
    Image.new("L", (1, 1), 12).save(path)
    assert visuals._with_vray_reflection(props, None)["metallic"] == 12 / 255
    assert cache.cache_info().currsize == 2
