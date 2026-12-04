"""Prepare the eight renderer benchmark scenarios from the verified local camera and fluid recordings."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


SCENE_SPECS = (
    (
        "office-bike",
        "Office Bike — patterned and glossy floors",
        "office_bike",
        "warp-native-gloss-guidance-20261202/comparison/kit/timings.json",
    ),
    (
        "hotel-large",
        "Hotel Suite Large — full bathroom sweep",
        "hotel_suite_large",
        "warp-gloss-response-fit-20261202/bathroom-kit-timing/timings.json",
    ),
    ("restaurant-water", "Restaurant Diner — falling water in the kitchen", "restaurant_diner", None),
    (
        "beechwood",
        "Beechwood — furnished interior and daylight",
        "Beechwood_0_int",
        "warp-live-beechwood-holdout-20261203/cameras.json",
    ),
    ("furnished-water", "Rs_int — moving water and glass", "Rs_int", "warp-live-wet-default-20261203/kit/timings.json"),
    ("house-fast", "House Single Floor — fast living-room sweep", "house_single_floor", None),
    ("two-mirrors", "Two mirrors — secondary reflections", None, "warp-two-mirror-transfer-20261202/cameras.json"),
    ("deforming-cloth", "Tabletop — deforming cloth and shadows", None, "warp-live-water-20261203/kit/timings.json"),
)
SCENARIOS = tuple(spec[0] for spec in SCENE_SPECS)


def load_recordings(recordings, target):
    for name, title, scene, source in SCENE_SPECS:
        folder = target / name
        folder.mkdir()
        metadata = json.loads((recordings / source).read_text()) if source else replacement_cameras(name)
        assert metadata["resolution"] == [1920, 1080]
        cameras = metadata["cameras"]
        if name == "deforming-cloth":
            # Keep the same framing while the cloth moves between the two tabletop objects.
            cameras = [dict(camera, look_at=[0.06, -0.03, 0.90]) for camera in cameras]
        motion = None
        if name == "furnished-water":
            motion = "water"
            meshes = recordings / "warp-live-wet-default-20261203/water"
            (folder / "motion").mkdir()
            for i in range(len(cameras)):
                shutil.copyfile(meshes / f"{i + 5:03d}.npz", folder / "motion" / f"{i:03d}.npz")
        if name == "deforming-cloth":
            motion = "cloth"
        if name == "restaurant-water":
            motion = "water"
        info = dict(
            name=name,
            title=title,
            scene=scene,
            motion=motion,
            source=source,
            resolution=metadata["resolution"],
            fps=metadata["fps"],
            cameras=cameras,
        )
        if name == "house-fast":
            info["rooms"] = ["living_room_0", "dining_room_0", "kitchen_0", "corridor_0", "garden_0"]
        (folder / "scenario.json").write_text(json.dumps(info, indent=2) + "\n")


def replacement_cameras(name):
    if name == "house-fast":
        fps = 24
        cameras = [
            dict(
                pos=[9.8 + 6.8 * t, 2.55, 1.53],
                look_at=[11.1 + 6.8 * t - 1.8 * np.sin(np.pi * t), -0.55, 1.2],
                up=[0, 0, 1],
                fov=52,
            )
            for t in np.linspace(0, 1, 72)
        ]
    else:
        fps = 30
        cameras = [
            dict(
                pos=[-6.5 + 0.12 * t, -2.05 + 1.5 * t, 1.53],
                look_at=[-8.35, -1.65, 0.47 + 0.78 * np.exp(-5 * t)],
                up=[0, 0, 1],
                fov=49,
            )
            for t in np.linspace(0, 1, 90)
        ]
    return dict(cameras=cameras, fps=fps, resolution=[1920, 1080])


def extend_recordings(source, target, seconds):
    """Extend the verified inputs at their existing playback rates."""
    for name in SCENARIOS:
        previous = source / name
        scene = json.loads((previous / "scenario.json").read_text())
        cameras = scene["cameras"]
        count = seconds * scene["fps"]
        if count <= len(cameras):
            raise ValueError(f"{name} requires a duration longer than its source sequence.")
        existing_cycle = scene.get("water_cycle_frames")
        if existing_cycle is not None:
            cameras = cameras[:existing_cycle]
        cycle = list(range(len(cameras)))
        if scene["motion"] != "water":
            cycle.extend(range(len(cameras) - 2, 0, -1))
        frame_indices = [cycle[frame % len(cycle)] for frame in range(count)]
        scene["cameras"] = [cameras[index] for index in frame_indices]
        scene["alignment_frames"] = 24
        folder = target / name
        folder.mkdir()
        if scene["motion"] == "water":
            scene["water_cycle_frames"] = len(cameras)
            for capture in ("kit-settled", "kit-optimized-settled"):
                suffix = "-cycle-reference" if existing_cycle is not None else ""
                reference = previous / f"{capture}{suffix}.mp4"
                if not reference.is_file():
                    raise FileNotFoundError(reference)
                (folder / f"{capture}-cycle-reference.mp4").symlink_to(reference.resolve())
            motion = folder / "motion"
            motion.mkdir()
            for index, source_index in enumerate(frame_indices):
                mesh = previous / "motion" / f"{source_index:03d}.npz"
                if not mesh.is_file():
                    raise FileNotFoundError(mesh)
                (motion / f"{index:03d}.npz").symlink_to(mesh.resolve())
        (folder / "scenario.json").write_text(json.dumps(scene, indent=2) + "\n")


def cloth_geometry(frame, table_top):
    """A repeatable deformation with fixed connectivity and per-vertex normals."""
    side = 31
    v, u = np.mgrid[-1 : 1 : complex(side), -1 : 1 : complex(side)].astype(np.float32)
    phase = frame * 0.23
    x, y = 0.32 + 0.27 * u, 0.06 + 0.20 * v
    angle = 4.7 * u + 2.4 * v - phase
    z = table_top + 0.058 + 0.035 * np.sin(angle) + 0.016 * v * np.cos(phase)
    positions = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    a = (np.arange((side - 1) * side).reshape(side - 1, side)[:, :-1]).ravel()
    indices = np.stack((a, a + 1, a + side + 1, a, a + side + 1, a + side), axis=1).reshape(-1, 3)
    du = (0.035 * 4.7 / 0.27) * np.cos(angle)
    dv = ((0.035 * 2.4) * np.cos(angle) + 0.016 * np.cos(phase)) / 0.20
    normals = np.stack((-du, -dv, np.ones_like(du)), axis=-1).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return dict(
        points=positions.astype(np.float32), indices=indices.astype(np.int32), normals=normals.astype(np.float32)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extend-seconds", type=int, help="Extend an existing suite to this duration per scene.")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    if args.extend_seconds is None:
        load_recordings(args.recordings.resolve(), args.output.resolve())
    else:
        extend_recordings(args.recordings.resolve(), args.output.resolve(), args.extend_seconds)
