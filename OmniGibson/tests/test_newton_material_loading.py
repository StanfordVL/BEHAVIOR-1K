"""Newton scene import must preserve the serial reader's material values and fallback behavior."""

from contextlib import ExitStack
from functools import lru_cache
from threading import Event, get_ident

import pytest
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from omnigibson.physics_backends import newton_visuals as visuals


def test_rebuild_without_simulator():
    from omnigibson.physics_backends.newton_backend import NewtonBackend

    with ExitStack() as resources, pytest.raises(RuntimeError, match="active simulator"):
        NewtonBackend()._rebuild_impl(None, None, resources)


@pytest.fixture
def material(tmp_path, monkeypatch):
    from newton._src.usd import utils as usd_utils

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Object/Visual")
    mat = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    assert mesh and mat and shader
    shader.SetSourceAssetSubIdentifier("OmniGibsonVRayMtl", "mdl")
    for name, value in (("metalness", 31), ("glossiness", 167)):
        path = tmp_path / f"{name}.png"
        Image.new("L", (4, 3), value).save(path)
        shader.CreateInput(f"{name}_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    assert binding
    binding.Bind(mat)
    props = {"texture": "albedo.png"}
    owner = get_ident()

    def resolve(prim):
        assert get_ident() == owner
        return props

    monkeypatch.setattr(usd_utils, "resolve_material_properties_for_prim", resolve)
    monkeypatch.setattr(visuals.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    # Isolate the process-wide cache without evicting entries belonging to other tests.
    reader = lru_cache(maxsize=4)(visuals._cached_texture_mean_luminance.__wrapped__)
    monkeypatch.setattr(visuals, "_cached_texture_mean_luminance", reader)
    return stage, mesh, props


def _run_prefetch(stage, roots):
    with ExitStack() as resources:
        pending = visuals.prefetch_vray_maps(stage, roots, resources)
        for tasks in pending.values():
            for task in tasks:
                task.result()


def test_prefetch_matches_serial_material_and_deduplicates_paths(material):
    stage, mesh, props = material
    expected = visuals._with_vray_reflection(props, mesh.GetPrim())
    assert expected == dict(props, metallic=31 / 255, roughness=1 - 167 / 255)
    cache = visuals._cached_texture_mean_luminance
    cache.cache_clear()
    _run_prefetch(stage, ["/Object", "/Object"])
    assert cache.cache_info().misses == cache.cache_info().currsize == 2
    assert cache.cache_info().hits == 0
    assert visuals._with_vray_reflection(props, mesh.GetPrim()) == expected
    assert cache.cache_info().hits == 2


@pytest.mark.parametrize("skip", ["invisible", "proxy", "collision", "subset", "metallic", "no_texture"])
def test_skip_unneeded_maps(material, skip):
    stage, mesh, props = material
    if skip == "invisible":
        mesh.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    elif skip == "proxy":
        mesh.CreatePurposeAttr().Set(UsdGeom.Tokens.proxy)
    elif skip == "collision":
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    elif skip == "subset":
        UsdGeom.Subset.Define(stage, "/Object/Visual/Faces")
    elif skip == "metallic":
        props["metallic"] = 0.3
    else:
        props.clear()
    _run_prefetch(stage, ["/Object"])
    assert visuals._cached_texture_mean_luminance.cache_info().misses == 0


def test_existing_roughness_avoids_glossiness(material):
    stage, mesh, props = material
    props["roughness"] = 0.8
    paths = list(visuals._scalar_map_paths(stage, "/Object"))
    assert len(paths) == 1 and paths[0].endswith("metalness.png")
    assert visuals._with_vray_reflection(props, mesh.GetPrim())["roughness"] == 0.8


@pytest.mark.parametrize("missing", [False, True])
def test_unreadable_map_uses_original_fallback(material, tmp_path, missing):
    stage, mesh, props = material
    path = tmp_path / "metalness.png"
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"not an image")
    _run_prefetch(stage, ["/Object"])
    assert visuals._with_vray_reflection(props, mesh.GetPrim()) == props
    # A failure must not poison a later load of a repaired file.
    Image.new("L", (2, 3), 255).save(path)
    assert visuals._with_vray_reflection(props, mesh.GetPrim())["metallic"] == 1.0


def test_warmup_preserves_cached_entries(material, tmp_path):
    stage, _, _ = material
    cache = visuals._cached_texture_mean_luminance
    for i in range(3):
        path = str(tmp_path / f"{i}.png")
        Image.new("L", (1, 1), i).save(path)
        visuals._texture_mean_luminance(path)
    before = cache.cache_info()
    _run_prefetch(stage, ["/Object"])
    assert cache.cache_info() == before


def test_serial_fallback(material, monkeypatch):
    stage, mesh, props = material
    monkeypatch.setattr(visuals.os, "sched_getaffinity", lambda pid: {0})
    _run_prefetch(stage, ["/Object"])
    assert visuals._cached_texture_mean_luminance.cache_info().misses == 0
    assert visuals._with_vray_reflection(props, mesh.GetPrim())["metallic"] == 31 / 255


def test_worker_start_failure_leaves_serial_reader_available(material, monkeypatch):
    stage, mesh, props = material

    def unavailable(*args, **kwargs):
        raise RuntimeError("cannot start a new thread")

    monkeypatch.setattr(visuals.ThreadPoolExecutor, "submit", unavailable)
    _run_prefetch(stage, ["/Object"])
    assert visuals._cached_texture_mean_luminance.cache_info().misses == 0
    assert visuals._with_vray_reflection(props, mesh.GetPrim())["roughness"] == 1 - 167 / 255


def test_wait_only_for_current_object_and_join_on_failure(material, monkeypatch, tmp_path):
    stage, mesh, props = material
    other = tmp_path / "later.png"
    Image.new("L", (1, 1), 57).save(other)
    owner = get_ident()
    entered, release, finished = Event(), Event(), Event()
    reader = visuals._texture_mean_luminance
    calls = []

    def paths(stage, root):
        assert get_ident() == owner
        yield str(tmp_path / "metalness.png")
        if root == "/Later":
            yield str(other)

    def load(path):
        calls.append((path, get_ident()))
        if path == str(other):
            entered.set()
            release.wait(timeout=10)
            finished.set()
        return reader(path)

    monkeypatch.setattr(visuals, "_scalar_map_paths", paths)
    monkeypatch.setattr(visuals, "_texture_mean_luminance", load)
    with pytest.raises(RuntimeError, match="import failure"), ExitStack() as resources:
        pending = visuals.prefetch_vray_maps(stage, ["/Object", "/Later"], resources)
        try:
            assert pending["/Object"][0] is pending["/Later"][0]
            pending["/Object"][0].result(timeout=10)
            assert entered.wait(timeout=10)
            assert not pending["/Later"][1].done()
            assert reader(str(tmp_path / "metalness.png")) == 31 / 255
            raise RuntimeError("import failure")
        finally:
            release.set()
    assert finished.is_set()
    assert len(calls) == 2
    assert all(thread != owner for path, thread in calls)


def test_map_replaced_after_prefetch(material, tmp_path):
    stage, mesh, props = material
    _run_prefetch(stage, ["/Object"])
    replacement = tmp_path / "new.png"
    Image.new("L", (1, 1), 18).save(replacement)
    replacement.replace(tmp_path / "metalness.png")
    assert visuals._with_vray_reflection(props, mesh.GetPrim())["metallic"] == 18 / 255


def test_scan_failure_preserves_regular_material_read(material, monkeypatch):
    stage, mesh, props = material

    def unreadable(stage, root):
        raise ValueError("unavailable during scan")

    monkeypatch.setattr(visuals, "_scalar_map_paths", unreadable)
    _run_prefetch(stage, ["/Object"])
    assert visuals._with_vray_reflection(props, mesh.GetPrim())["metallic"] == 31 / 255
