"""Display Warp frames and provide desktop camera navigation through Pyglet.

The window presents the scene camera beside a left sidebar for robot camera
feeds, FPS, and scene counts.
Mouse input updates the camera position and target for orbiting, panning, and
zooming. Resizing scales the displayed image while preserving the camera's capture
resolution. The backend loads this module when it opens the interactive window.
"""

import numpy as np

SIDEBAR_WIDTH = 280
SIDEBAR_MARGIN = 16


class _WarpViewer:
    """Mouse-operated camera and a read-only sidebar; keyboard events belong to teleop."""

    def __init__(self, camera, width, height):
        import pyglet

        self.camera = camera
        self.camera_frames = ()
        self.aspect = width / height
        screen = pyglet.display.get_display().get_default_screen()
        scale = min(1, (screen.width * 0.9 - SIDEBAR_WIDTH) / width, screen.height * 0.9 / height)
        width, height = int(width * scale), int(height * scale)
        self.width, self.height = width, height
        self.dragging_view = False
        self.window = pyglet.window.Window(
            width + SIDEBAR_WIDTH, height, caption="OmniGibson — Warp pt1_oidn", resizable=True
        )
        self.window.set_minimum_size(640, 540)
        self.window.push_handlers(self.on_mouse_press, self.on_mouse_release, self.on_mouse_drag, self.on_mouse_scroll)
        self.background = pyglet.shapes.Rectangle(0, 0, SIDEBAR_WIDTH, height, color=(28, 31, 38))
        self.label = pyglet.text.Label(
            "",
            x=SIDEBAR_MARGIN,
            y=SIDEBAR_MARGIN,
            width=SIDEBAR_WIDTH - 2 * SIDEBAR_MARGIN,
            multiline=True,
            anchor_y="bottom",
            font_size=11,
            color=(225, 230, 240, 255),
        )
        self.window.push_handlers(on_resize=self.on_resize)

    def on_resize(self, width, height):
        self.width, self.height = max(1, width - SIDEBAR_WIDTH), max(1, height)
        self.background.height = self.height

    def on_mouse_press(self, x, y, button, modifiers):
        self.dragging_view = SIDEBAR_WIDTH <= x < SIDEBAR_WIDTH + self.width and 0 <= y < self.height

    def on_mouse_release(self, x, y, button, modifiers):
        self.dragging_view = False

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        from pyglet.window import mouse

        if not self.dragging_view:
            return
        pos = np.asarray(self.camera["pos"], dtype=float)
        target = np.asarray(self.camera["look_at"], dtype=float)
        offset = pos - target
        distance = np.linalg.norm(offset)
        view_height = min(self.height, self.width / self.aspect)
        view_width = view_height * self.aspect
        if buttons & mouse.MIDDLE:
            forward = -offset / distance
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            scale = 2 * distance * np.tan(np.radians(self.camera["fov"]) / 2) / view_height
            delta = (-dx * right - dy * up) * scale
            pos, target = pos + delta, target + delta
        elif buttons & (mouse.LEFT | mouse.RIGHT):
            yaw = np.arctan2(offset[1], offset[0]) - dx / view_width * np.pi
            pitch = np.clip(np.arcsin(offset[2] / distance) - dy / view_height * np.pi, -1.5, 1.5)
            offset = distance * np.array(
                [
                    np.cos(pitch) * np.cos(yaw),
                    np.cos(pitch) * np.sin(yaw),
                    np.sin(pitch),
                ]
            )
            if buttons & mouse.LEFT:
                pos = target + offset  # Orbit the current target.
            else:
                target = pos - offset  # Look around from the current position.
        self.camera.update(pos=pos, look_at=target)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if not (SIDEBAR_WIDTH <= x < SIDEBAR_WIDTH + self.width and 0 <= y < self.height):
            return
        target = np.asarray(self.camera["look_at"], dtype=float)
        offset = np.asarray(self.camera["pos"], dtype=float) - target
        distance = np.linalg.norm(offset)
        new_distance = np.clip(distance * np.exp(np.clip(-scroll_y * 0.12, -10, 10)), 0.1, 100)
        self.camera["pos"] = target + offset * (new_distance / distance)

    @staticmethod
    def _draw_frame(frame, x, y, width, height):
        import pyglet

        frame_height, frame_width, channels = frame.shape
        scale = min(width / frame_width, height / frame_height)
        display_width, display_height = frame_width * scale, frame_height * scale
        pixel_format = "RGBA" if channels == 4 else "RGB"
        image = pyglet.image.ImageData(
            frame_width, frame_height, pixel_format, frame.tobytes(), pitch=-frame_width * channels
        )
        image.blit(
            x + (width - display_width) / 2,
            y + (height - display_height) / 2,
            width=display_width,
            height=display_height,
        )

    def draw(self, frame, fps, model):
        self.window.switch_to()
        self.window.clear()
        self._draw_frame(frame, SIDEBAR_WIDTH, 0, self.width, self.height)
        self.background.draw()
        self.label.text = (
            f"FPS: {fps:.1f}\n\n"
            f"Worlds: {model.world_count}\n"
            f"Bodies: {model.body_count}\n"
            f"Shapes: {model.shape_count}\n"
            f"Joints: {model.joint_count}"
        )
        if self.camera_frames:
            available_height = max(1, self.height - self.label.content_height - 3 * SIDEBAR_MARGIN)
            cell_height = available_height / len(self.camera_frames)
            for index, camera_frame in enumerate(self.camera_frames, start=1):
                self._draw_frame(
                    camera_frame,
                    SIDEBAR_MARGIN,
                    self.height - SIDEBAR_MARGIN - index * cell_height,
                    SIDEBAR_WIDTH - 2 * SIDEBAR_MARGIN,
                    cell_height,
                )
        self.label.draw()
        self.window.flip()
