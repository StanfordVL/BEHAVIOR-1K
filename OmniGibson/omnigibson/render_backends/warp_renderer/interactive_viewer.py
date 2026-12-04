"""Display Warp frames and provide desktop camera navigation through Pyglet.

The window presents the scene camera between a left dock for robot camera feeds
and a right panel for FPS and scene counts.
Mouse input updates the camera position and target for orbiting, panning, and
zooming. Resizing scales the displayed image while preserving the camera's capture
resolution. The backend loads this module when it opens the interactive window.
"""

import numpy as np

from omnigibson import __version__

STATS_WIDTH = 192
TOOLBAR_HEIGHT = 52
BUTTON_WIDTH = 130
BUTTON_HEIGHT = 36
BUTTON_Y_OFFSET = (TOOLBAR_HEIGHT - BUTTON_HEIGHT) // 2
PANEL_MARGIN = 12


class _WarpViewer:
    """Mouse-operated camera with a robot camera dock and scene stats."""

    def __init__(self, camera, width, height):
        import pyglet

        self.camera = camera
        self.camera_frames = ()
        self.dock_visible = True
        self.starting_view = None
        self.reset_requested = False
        self.aspect = width / height
        screen = pyglet.display.get_display().get_default_screen()
        scale = min(1, (screen.width * 0.9 - STATS_WIDTH) / width, (screen.height * 0.9 - TOOLBAR_HEIGHT) / height)
        width, height = int(width * scale), int(height * scale)
        self.dragging_view = False
        self.window = pyglet.window.Window(
            max(640, width + STATS_WIDTH),
            max(540, height + TOOLBAR_HEIGHT),
            caption=f"OmniGibson v{__version__}",
            resizable=True,
        )
        self.window.set_minimum_size(640, 540)
        self.window.push_handlers(self.on_mouse_press, self.on_mouse_release, self.on_mouse_drag, self.on_mouse_scroll)
        self.dock_background = pyglet.shapes.Rectangle(0, 0, 0, height, color=(28, 31, 38))
        self.stats_background = pyglet.shapes.Rectangle(0, 0, STATS_WIDTH, height, color=(28, 31, 38))
        self.toolbar = pyglet.shapes.Rectangle(0, 0, 0, TOOLBAR_HEIGHT, color=(37, 43, 53))
        self.buttons = [
            (
                pyglet.shapes.Rectangle(0, 0, BUTTON_WIDTH, BUTTON_HEIGHT, color=(65, 75, 91)),
                pyglet.text.Label(text, anchor_x="center", anchor_y="center", font_size=14),
            )
            for text in ("Reset view", "Hide cameras")
        ]
        self.label = pyglet.text.Label(
            "",
            width=STATS_WIDTH - 2 * PANEL_MARGIN,
            multiline=True,
            anchor_y="top",
            font_size=16,
            color=(240, 244, 252, 255),
        )

    def _scene_bounds(self):
        width = self.window.width - STATS_WIDTH
        dock_width = width // 3 if self.dock_visible and self.camera_frames else 0
        return dock_width, width - dock_width, self.window.height - TOOLBAR_HEIGHT

    def _remember_starting_view(self):
        # Examples may set the camera after the window opens.
        if self.starting_view is None:
            self.starting_view = {key: np.array(self.camera[key]) for key in ("pos", "look_at", "up")}

    def on_mouse_press(self, x, y, button, modifiers):
        from pyglet.window import mouse

        scene_x, width, height = self._scene_bounds()
        self.dragging_view = scene_x <= x < scene_x + width and 0 <= y < height
        if self.dragging_view:
            self._remember_starting_view()
        button_y = height + BUTTON_Y_OFFSET
        if button != mouse.LEFT or not button_y <= y < button_y + BUTTON_HEIGHT:
            return
        button_x = x - scene_x - PANEL_MARGIN
        if 0 <= button_x < BUTTON_WIDTH:
            self._remember_starting_view()
            self.reset_requested = True
        elif self.camera_frames and BUTTON_WIDTH + PANEL_MARGIN <= button_x < 2 * BUTTON_WIDTH + PANEL_MARGIN:
            self.dock_visible = not self.dock_visible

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
        _, width, height = self._scene_bounds()
        view_height = min(height, width / self.aspect)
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
        scene_x, width, height = self._scene_bounds()
        if not (scene_x <= x < scene_x + width and 0 <= y < height):
            return
        self._remember_starting_view()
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
        scene_x, width, height = self._scene_bounds()
        self._draw_frame(frame, scene_x, 0, width, height)
        self.stats_background.position = (scene_x + width, 0)
        self.stats_background.height = self.window.height
        self.stats_background.draw()
        self.label.position = (scene_x + width + PANEL_MARGIN, self.window.height - PANEL_MARGIN, 0)
        self.label.text = (
            f"FPS: {fps:.1f}\n\n"
            f"Worlds: {model.world_count}\n"
            f"Bodies: {model.body_count}\n"
            f"Shapes: {model.shape_count}\n"
            f"Joints: {model.joint_count}"
        )
        if scene_x:
            self.dock_background.width = scene_x
            self.dock_background.height = self.window.height
            self.dock_background.draw()
            cell_height = (self.window.height - 2 * PANEL_MARGIN) / len(self.camera_frames)
            for index, camera_frame in enumerate(self.camera_frames, start=1):
                self._draw_frame(
                    camera_frame,
                    PANEL_MARGIN,
                    self.window.height - PANEL_MARGIN - index * cell_height,
                    scene_x - 2 * PANEL_MARGIN,
                    cell_height,
                )
        self.toolbar.position = (scene_x, height)
        self.toolbar.width = width
        self.toolbar.draw()
        self.buttons[1][1].text = "Hide cameras" if self.dock_visible else "Show cameras"
        for index, (button, label) in enumerate(self.buttons[: 2 if self.camera_frames else 1]):
            x = scene_x + PANEL_MARGIN + index * (BUTTON_WIDTH + PANEL_MARGIN)
            button.position = (x, height + BUTTON_Y_OFFSET)
            label.position = (x + BUTTON_WIDTH / 2, height + TOOLBAR_HEIGHT / 2, 0)
            button.draw()
            label.draw()
        self.label.draw()
        self.window.flip()
