# Generated from physics_suite/framework/rgb.py by tools/sync_to_repo.py; edit the source.
# source sha256: 8f7962b5454f50a1
"""Rendered (RGB) video through og.sim.viewer_camera.

Needs a render backend that supports camera capture (gm.RENDER_BACKEND in {"gl", "ovrtx", "kit"}). A run records RGB
ONLY when it asks for it with the run param ``render=<backend>`` (_lib.runner calls request() and sets
gm.RENDER_BACKEND before launch). Without it RGBRecorder is a no-op, whatever renderer the backend runs with (PhysX
always runs Kit): the reference and the backend under test take the same code path.

PhysX: aiming the viewer camera after play (resizing it / adding the rgb modality to its VisionSensor) invalidates
the PhysX simulation view, so articulation views go stale ("articulation view is not valid"). aim() therefore
refreshes OmniGibson's handles once (og.sim.update_handles()) when the backend is PhysX and the sim is playing; the
refresh is recorded in close() as handles_refreshed. Physics-neutral: verified with a state-hash A/B (2026-12-02, see
FINDINGS_PENDING). PHYSICS_SUITE_RGB_REFRESH=0 disables it (only for that A/B). Aiming before og.sim.play() avoids the
problem altogether.

Frames are piped straight into ffmpeg (libx264, yuv420p), so memory stays flat for long runs.
"""

import math
import os
import subprocess

import torch as th


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """World orientation (x, y, z, w) of a USD camera at @eye looking at @target (camera looks along local -Z,
    local +Y is up)."""
    import omnigibson.utils.transform_utils as T

    eye, target, up = (th.tensor(v, dtype=th.float32) for v in (eye, target, up))
    fwd = target - eye
    fwd = fwd / fwd.norm()
    right = th.linalg.cross(fwd, up)
    if right.norm() < 1e-6:  # looking straight up/down
        right = th.linalg.cross(fwd, th.tensor([0.0, 1.0, 0.0]))
    right = right / right.norm()
    cam_up = th.linalg.cross(right, fwd)
    rot = th.stack([right, cam_up, -fwd], dim=1)  # columns = camera x, y, z axes in world
    return T.mat2quat(rot)


def orbit_eye(target, distance, azimuth_deg, elevation_deg):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (
        target[0] + distance * math.cos(el) * math.cos(az),
        target[1] + distance * math.cos(el) * math.sin(az),
        target[2] + distance * math.sin(el),
    )


DIAGNOSTIC_WATER = ((0.10, 0.45, 0.95), 0.8)


def tint_fluids(color_opacity=DIAGNOSTIC_WATER):
    """Draw fluid surfaces in a saturated colour on Newton viewer backends (in-process patch, repo untouched).

    OmniGibson derives the colour/opacity from the material preset: clear water comes out near-white at ~0.35
    opacity, which is invisible against a white pot. The geometry (reconstructed surface mesh) is unchanged."""
    import omnigibson.render_backends.newton_viewer_backend as nvb

    nvb._fluid_look = lambda system: color_opacity


_REQUESTED = {"render": None}


def request(render):
    """Called by _lib.runner with the run's `render` param (None / "none": no RGB)."""
    _REQUESTED["render"] = None if render in (None, "none", "None", False) else str(render)


def requested():
    return _REQUESTED["render"]


class RGBRecorder:
    def __init__(self, out_path, fps, every=1, width=960, height=540, tint=True):
        from omnigibson.macros import gm

        self.enabled = requested() is not None and gm.RENDER_BACKEND != "none"
        self.tint = bool(tint) and gm.RENDER_BACKEND in ("gl", "ovrtx")
        if self.enabled and self.tint:
            tint_fluids()
        self.out_path, self.fps, self.every = out_path, fps, max(1, int(every))
        self.width, self.height = width, height
        self.proc = None
        self.n_frames = 0
        self.error = None
        self.handles_refreshed = 0

    def aim(self, eye, target):
        if not self.enabled:
            return
        import omnigibson as og
        from omnigibson.macros import gm

        cam = og.sim.viewer_camera
        cam.image_width, cam.image_height = self.width, self.height
        cam.set_position_orientation(position=th.tensor(eye, dtype=th.float32), orientation=look_at_quat(eye, target))
        if "rgb" not in cam.modalities:
            cam.add_modality("rgb")
        for _ in range(3):  # let the renderer pick up the new camera pose before the first captured frame
            og.sim.render()
        if (
            gm.PHYSICS_BACKEND == "physx"
            and og.sim.is_playing()
            and os.environ.get("PHYSICS_SUITE_RGB_REFRESH", "1") != "0"
        ):
            og.sim.update_handles()  # the camera change invalidated the PhysX simulation view (module doc)
            self.handles_refreshed += 1

    def _grab(self):
        import omnigibson as og

        obs, _ = og.sim.viewer_camera.get_obs()
        img = obs["rgb"]
        img = img.cpu() if hasattr(img, "cpu") else th.as_tensor(img)
        img = img[..., :3]
        if img.dtype != th.uint8:
            img = (img.float().clamp(0, 1) * 255).to(th.uint8) if img.max() <= 1.0 else img.to(th.uint8)
        return img.contiguous().numpy()

    def maybe(self, step_idx, force=False):
        if not self.enabled or self.error or not (force or step_idx % self.every == 0):
            return
        try:
            frame = self._grab()
            if self.proc is None:
                h, w = frame.shape[:2]
                self.proc = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        f"{w}x{h}",
                        "-r",
                        str(self.fps),
                        "-i",
                        "pipe:",
                        "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-crf",
                        "20",
                        str(self.out_path),
                    ],
                    stdin=subprocess.PIPE,
                )
            self.proc.stdin.write(frame.tobytes())
            self.n_frames += 1
        except Exception as e:  # noqa: BLE001  rendering must never fail the physics test
            self.error = repr(e)

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        return {
            "enabled": self.enabled,
            "frames": self.n_frames,
            "error": self.error,
            "fluid_tint": self.tint,
            "handles_refreshed": self.handles_refreshed,
            "path": str(self.out_path) if self.n_frames else None,
        }
