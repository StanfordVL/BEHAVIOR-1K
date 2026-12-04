"""Author the shared falling-water geometry for the diner rendering benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


def record_drop(folder):
    scene = json.loads((folder / "scenario.json").read_text())
    if scene["name"] != "restaurant-water":
        raise ValueError("The water drop belongs to the restaurant-water scenario.")

    index = np.arange(3072)
    z = 1 - 2 * (index + 0.5) / len(index)
    theta = np.pi * (3 - np.sqrt(5)) * index
    radius = np.sqrt(1 - z**2)
    sphere = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z))
    faces = ConvexHull(sphere).simplices.copy()
    triangles = sphere[faces]
    orientation = np.einsum(
        "ij,ij->i", np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), triangles[:, 0]
    )
    faces[orientation < 0] = faces[orientation < 0][:, ::-1]
    faces = faces.astype(np.int32)

    drop_radius = 0.285
    floor = 0.009
    release_height = 1.61
    fall_time = np.sqrt(2 * (release_height - drop_radius - floor) / 9.81)
    impact_time = 0.15 + fall_time * 1.8
    motion = folder / "motion"
    motion.mkdir(exist_ok=True)
    bounds = []
    for frame in range(len(scene["cameras"])):
        time = frame / scene["fps"]
        elapsed = max(0.0, (time - 0.15) / 1.8)
        after_impact = max(0.0, time - impact_time)
        vertical = 0.055 + (drop_radius - 0.055) * np.exp(-7 * after_impact)
        horizontal = drop_radius * np.sqrt(drop_radius / vertical)
        height = max(floor + vertical, release_height - 0.5 * 9.81 * elapsed**2)
        points = sphere * [horizontal, horizontal, vertical]
        ripple = 0.024 * (1 - np.exp(-18 * after_impact)) * np.exp(-3 * after_impact)
        points[:, 2] += ripple * np.maximum(z, 0) ** 2 * np.sin(24 * radius - 22 * after_impact)
        points += [-8.35, -1.65, height]
        a, b, c = points[faces].transpose(1, 0, 2)
        face_normals = np.cross(b - a, c - a)
        normals = np.zeros_like(points)
        for corner in faces.T:
            np.add.at(normals, corner, face_normals)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        np.savez_compressed(
            motion / f"{frame:03d}.npz",
            points=points.astype(np.float32),
            indices=faces.ravel(),
            normals=normals.astype(np.float32),
        )
        bounds.append([points.min(axis=0).tolist(), points.max(axis=0).tolist()])
    (folder / "water-drop.json").write_text(
        json.dumps(
            {
                "motion": "scripted",
                "fps": scene["fps"],
                "impact_time_s": impact_time,
                "bounds": bounds,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    record_drop(parser.parse_args().folder)
