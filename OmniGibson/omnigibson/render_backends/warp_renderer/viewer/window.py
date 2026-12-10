"""Display Warp frames and provide desktop camera navigation through Pyglet.

The window presents the scene camera between a left panel for the USD stage and
prim properties and a right dock for robot camera feeds. A collapsible bar in the
scene viewport displays performance and model counts. Drag either divider to resize its pane.
Mouse input updates the camera position and target for orbiting, panning, and
zooming. Resizing scales the displayed image while preserving the camera's capture
resolution. UI text is rasterized at the desktop's scale in framebuffer pixels.
The backend loads this module when it opens the interactive window.
"""

import numpy as np

from omnigibson import __version__

SIDEBAR_WIDTH = 288
DIVIDER_WIDTH = 8
MIN_DOCK_WIDTH = 128
MIN_SIDEBAR_WIDTH = 160
HEADER_HEIGHT = 32
STATS_BUTTON_WIDTH = 104
STATS_PADDING = 6
LABEL_FONT_SIZE = 16
BUTTON_WIDTH = 130
BUTTON_HEIGHT = 36
PANEL_MARGIN = 12
MIN_SCENE_WIDTH = 296
BORDER_COLOR = (88, 96, 110)
DIVIDER_COLOR = (51, 58, 71)
ACTIVE_DIVIDER_COLOR = (118, 146, 183)
AXIS_COLORS = ((255, 95, 94), (105, 238, 112), (92, 173, 255))


class _WarpViewer:
    """Mouse-operated camera with a robot camera dock and a scene sidebar."""

    def __init__(self, camera, width, height):
        import pyglet

        # Use native framebuffer pixels for the window and its input events.
        pyglet.options.dpi_scaling = "scaled"
        from pyglet.window import key

        class ViewerWindow(pyglet.window.Window):
            frame_requested = False

            def dispatch_event(self, event_type, *args):
                # Reserve F before a teleoperation handler can consume it.
                if event_type in ("on_key_press", "on_key_release"):
                    symbol, modifiers = args
                    if symbol == key.F and not modifiers & (key.MOD_CTRL | key.MOD_ALT | key.MOD_COMMAND):
                        if event_type == "on_key_press":
                            self.frame_requested = True
                        return pyglet.event.EVENT_HANDLED
                return super().dispatch_event(event_type, *args)

        self.camera = camera
        self.camera_frames = ()
        self.camera_names = ()
        self.starting_view = None
        self.reset_requested = False
        self._dock_fraction = 1 / 3
        self._feed_fraction = 0.5
        self._sidebar_width = SIDEBAR_WIDTH
        self._stats_expanded = True
        self._stats_height = 0
        self._divider_drag = None
        self._pointer = (-1, -1)
        self._pick_press = None
        self.pick_position = None
        self.stage_browser = None
        self.aspect = width / height
        screen = pyglet.display.get_display().get_default_screen()
        # Cocoa reports display sizes in points. The offscreen screen has no DPI.
        self._cocoa = pyglet.compat_platform == "darwin"
        desktop_scale = 1 if self._cocoa or pyglet.options.headless else screen.get_scale()
        scale = min(
            1,
            (screen.width * 0.9 / desktop_scale - SIDEBAR_WIDTH) / width,
            (screen.height * 0.9 / desktop_scale - HEADER_HEIGHT) / height,
        )
        width, height = int(width * scale), int(height * scale)
        self.dragging_view = False
        self.window = ViewerWindow(
            max(640, width + SIDEBAR_WIDTH),
            max(540, height + HEADER_HEIGHT),
            caption=f"OmniGibson v{__version__}",
            resizable=True,
        )
        self._display_size = None
        self.window.push_handlers(
            self.on_mouse_press, self.on_mouse_release, self.on_mouse_drag, self.on_mouse_scroll, self.on_mouse_motion
        )
        self._resize_cursor = self.window.get_system_mouse_cursor(self.window.CURSOR_SIZE_LEFT_RIGHT)
        self._vertical_resize_cursor = self.window.get_system_mouse_cursor(self.window.CURSOR_SIZE_UP_DOWN)
        self.dock_background = pyglet.shapes.Rectangle(0, 0, 0, height, color=(0, 0, 0))
        self.sidebar_background = pyglet.shapes.Rectangle(0, 0, SIDEBAR_WIDTH, height, color=(28, 31, 38))
        self.scene_header = pyglet.shapes.Rectangle(0, 0, 0, HEADER_HEIGHT, color=(37, 43, 53))
        self._stats_button = pyglet.shapes.Rectangle(0, 0, STATS_BUTTON_WIDTH, HEADER_HEIGHT, color=(65, 75, 91))
        self._stats_background = pyglet.shapes.Rectangle(0, 0, 0, 0, color=(28, 31, 38, 238))
        self._pane_border = pyglet.shapes.Box(0, 0, 0, 0, color=BORDER_COLOR)
        self._divider = pyglet.shapes.Rectangle(0, 0, DIVIDER_WIDTH, 0)
        self._axis_line = pyglet.shapes.Line(0, 0, 0, 0, thickness=3)
        self._axis_label = pyglet.text.Label("", anchor_x="center", anchor_y="center", font_size=12, weight="bold")
        self._heading = pyglet.text.Label("", anchor_y="center", font_size=LABEL_FONT_SIZE, color=(240, 244, 252, 255))
        self.reset_button = pyglet.shapes.Rectangle(
            PANEL_MARGIN, PANEL_MARGIN, BUTTON_WIDTH, BUTTON_HEIGHT, color=(65, 75, 91)
        )
        self.reset_label = pyglet.text.Label(
            "Reset view", anchor_x="center", anchor_y="center", font_size=LABEL_FONT_SIZE
        )
        self._stats_label = pyglet.text.Label(
            "",
            width=MIN_SCENE_WIDTH - 2 * PANEL_MARGIN,
            multiline=True,
            anchor_y="top",
            font_size=LABEL_FONT_SIZE,
            color=(240, 244, 252, 255),
        )

    @property
    def ui_width(self):
        return round(self.window.width / self.window.scale)

    @property
    def ui_height(self):
        return round(self.window.height / self.window.scale)

    def _prepare_display(self):
        from pyglet.gl import glViewport
        from pyglet.math import Mat4

        width, height = self.window.get_framebuffer_size()
        scale = self.window.scale
        if (width, height, scale) != self._display_size:
            if self._display_size is None or scale != self._display_size[2]:
                for label in (self._heading, self.reset_label, self._stats_label, self._axis_label):
                    label.dpi = round(96 * scale)
                minimum_scale = 1 if self._cocoa else scale
                self.window.set_minimum_size(round(640 * minimum_scale), round(540 * minimum_scale))
            self._pixel_projection = Mat4.orthogonal_projection(0, width, 0, height, -8192, 8192)
            self._ui_projection = Mat4.orthogonal_projection(0, self.ui_width, 0, self.ui_height, -8192, 8192)
            self._display_size = (width, height, scale)
            glViewport(0, 0, width, height)
        self.window.projection = self._ui_projection

    def _draw_label(self, label, x, y):
        # Position glyphs on native pixel boundaries and draw at the rasterized size.
        scale = self.window.scale
        label.position = (round(x * scale), round(y * scale), 0)
        self.window.projection = self._pixel_projection
        label.draw()
        self.window.projection = self._ui_projection

    def _panel_widths(self):
        show_dock = bool(self.camera_frames)
        dock_minimum = MIN_DOCK_WIDTH + DIVIDER_WIDTH if show_dock else 0
        sidebar_limit = self.ui_width - MIN_SCENE_WIDTH - DIVIDER_WIDTH - dock_minimum
        sidebar = min(self._sidebar_width, sidebar_limit)
        available = self.ui_width - sidebar - DIVIDER_WIDTH
        dock = 0
        if show_dock:
            dock = int(
                np.clip(
                    round(available * self._dock_fraction), MIN_DOCK_WIDTH, available - MIN_SCENE_WIDTH - DIVIDER_WIDTH
                )
            )
        return dock, sidebar

    def _scene_bounds(self):
        dock, sidebar = self._panel_widths()
        left = sidebar + DIVIDER_WIDTH
        right = self.ui_width - (dock + DIVIDER_WIDTH if dock else 0)
        return left, right - left, self.ui_height - HEADER_HEIGHT

    def _scene_input_height(self, height):
        return height - self._stats_height if self._stats_expanded else height

    def _divider_at(self, x):
        dock, sidebar = self._panel_widths()
        if sidebar - 1 <= x <= sidebar + DIVIDER_WIDTH:
            return "sidebar"
        dock_x = self.ui_width - dock
        if dock and dock_x - DIVIDER_WIDTH - 1 <= x <= dock_x:
            return "dock"
        return None

    def _feed_heights(self):
        count = len(self.camera_frames)
        available = self.ui_height - HEADER_HEIGHT - (count - 1) * DIVIDER_WIDTH
        if count == 2:
            top = int(np.clip(round(available * self._feed_fraction), 80, available - 80))
            return top, available - top
        return (available / count,) * count

    def _feed_divider_at(self, x, y):
        dock, _ = self._panel_widths()
        if dock and self.ui_width - dock <= x < self.ui_width and len(self.camera_frames) == 2:
            top = self.ui_height - HEADER_HEIGHT - self._feed_heights()[0]
            return top - DIVIDER_WIDTH <= y <= top
        return False

    def _remember_starting_view(self):
        # Examples may set the camera after the window opens.
        if self.starting_view is None:
            self.starting_view = {key: np.array(self.camera[key]) for key in ("pos", "look_at", "up")}

    def on_mouse_press(self, x, y, button, modifiers):
        from pyglet.window import mouse

        scale = self.window.scale
        x, y = x / scale, y / scale
        divider = self._divider_at(x)
        if button == mouse.LEFT and self._feed_divider_at(x, y):
            self._divider_drag = ("feeds", y, self._feed_heights()[0])
            self.dragging_view = False
            return
        if button == mouse.LEFT and divider:
            dock, sidebar = self._panel_widths()
            self._divider_drag = (divider, x, dock if divider == "dock" else sidebar)
            self.dragging_view = False
            return
        scene_x, width, height = self._scene_bounds()
        right = scene_x + width
        if button == mouse.LEFT and right - STATS_BUTTON_WIDTH <= x < right and height <= y < height + HEADER_HEIGHT:
            self._stats_expanded = not self._stats_expanded
            self.dragging_view = False
            return
        self.dragging_view = scene_x <= x < right and 0 <= y < self._scene_input_height(height)
        if self.dragging_view:
            self._remember_starting_view()
            if button == mouse.LEFT:
                self._pick_press = (x, y)
        sidebar = scene_x - DIVIDER_WIDTH
        if button == mouse.LEFT and 0 <= x < sidebar:
            if PANEL_MARGIN <= x < PANEL_MARGIN + BUTTON_WIDTH and PANEL_MARGIN <= y < PANEL_MARGIN + BUTTON_HEIGHT:
                self._remember_starting_view()
                self.reset_requested = True
            elif self.stage_browser is not None:
                self.stage_browser.press(x, y, sidebar, self.ui_height)

    def on_mouse_release(self, x, y, button, modifiers):
        from pyglet.window import mouse

        if button == mouse.LEFT and self._pick_press is not None:
            scale = self.window.scale
            self.pick_position = (x / scale, y / scale)
        self._pick_press = None
        self.dragging_view = False
        self._divider_drag = None
        self.on_mouse_motion(x, y, 0, 0)

    def on_mouse_motion(self, x, y, dx, dy):
        scale = self.window.scale
        x, y = x / scale, y / scale
        self._pointer = (x, y)
        cursor = self._resize_cursor if self._divider_at(x) else None
        if self._feed_divider_at(x, y):
            cursor = self._vertical_resize_cursor
        self.window.set_mouse_cursor(cursor)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        from pyglet.window import mouse

        scale = self.window.scale
        x, y, dx, dy = x / scale, y / scale, dx / scale, dy / scale
        if self._divider_drag is not None:
            divider, start_x, start_width = self._divider_drag
            if divider == "feeds":
                available = self.ui_height - HEADER_HEIGHT - DIVIDER_WIDTH
                self._feed_fraction = np.clip(start_width + start_x - y, 80, available - 80) / available
                return
            dock, sidebar = self._panel_widths()
            if divider == "dock":
                available = self.ui_width - sidebar - DIVIDER_WIDTH
                limit = available - MIN_SCENE_WIDTH - DIVIDER_WIDTH
                self._dock_fraction = np.clip(start_width + start_x - x, MIN_DOCK_WIDTH, limit) / available
            else:
                dock_space = dock + DIVIDER_WIDTH if dock else 0
                limit = self.ui_width - MIN_SCENE_WIDTH - DIVIDER_WIDTH - dock_space
                self._sidebar_width = int(np.clip(start_width + x - start_x, MIN_SIDEBAR_WIDTH, limit))
                if dock:
                    self._dock_fraction = dock / (self.ui_width - self._sidebar_width - DIVIDER_WIDTH)
            return
        if not self.dragging_view:
            return
        if self._pick_press is not None:
            dx, dy = x - self._pick_press[0], y - self._pick_press[1]
            if dx * dx + dy * dy <= 9:
                return
            self._pick_press = None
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
        scale = self.window.scale
        x, y = x / scale, y / scale
        scene_x, width, height = self._scene_bounds()
        sidebar = scene_x - DIVIDER_WIDTH
        if self.stage_browser is not None and 0 <= x < sidebar:
            self.stage_browser.scroll(y, scroll_y, sidebar, self.ui_height)
            return
        if not (scene_x <= x < scene_x + width and 0 <= y < self._scene_input_height(height)):
            return
        self._remember_starting_view()
        target = np.asarray(self.camera["look_at"], dtype=float)
        offset = np.asarray(self.camera["pos"], dtype=float) - target
        distance = np.linalg.norm(offset)
        new_distance = np.clip(distance * np.exp(np.clip(-scroll_y * 0.12, -10, 10)), 0.1, 100)
        self.camera["pos"] = target + offset * (new_distance / distance)

    @staticmethod
    def _frame_bounds(frame_width, frame_height, x, y, width, height):
        scale = min(width / frame_width, height / frame_height)
        display_width, display_height = frame_width * scale, frame_height * scale
        return (
            x + (width - display_width) / 2,
            y + (height - display_height) / 2,
            display_width,
            display_height,
        )

    def take_pick_pixel(self, width, height):
        x, y = self.pick_position
        self.pick_position = None
        scene_x, scene_width, scene_height = self._scene_bounds()
        left, bottom, display_width, display_height = self._frame_bounds(
            width, height, scene_x, 0, scene_width, scene_height
        )
        if left <= x < left + display_width and bottom <= y < min(
            bottom + display_height, self._scene_input_height(scene_height)
        ):
            px = int((x - left) * width / display_width)
            py = height - 1 - int((y - bottom) * height / display_height)
            return px, py
        return None

    @staticmethod
    def _draw_frame(frame, x, y, width, height):
        import pyglet

        frame_height, frame_width, channels = frame.shape
        left, bottom, display_width, display_height = _WarpViewer._frame_bounds(
            frame_width, frame_height, x, y, width, height
        )
        pixel_format = "RGBA" if channels == 4 else "RGB"
        image = pyglet.image.ImageData(
            frame_width, frame_height, pixel_format, frame.tobytes(), pitch=-frame_width * channels
        )
        image.blit(
            left,
            bottom,
            width=display_width,
            height=display_height,
        )

    def _draw_pane_borders(self, dock, scene_x, scene_width, sidebar):
        height = self.ui_height
        dock_x = self.ui_width - dock
        for x, width in ((0, sidebar), (scene_x, scene_width), (dock_x, dock)):
            if width:
                self._pane_border.position = (x, 0)
                self._pane_border.width = width
                self._pane_border.height = height
                self._pane_border.draw()
        active = self._divider_drag[0] if self._divider_drag else self._divider_at(self._pointer[0])
        for side, x in (("sidebar", sidebar), ("dock", dock_x - DIVIDER_WIDTH)):
            if side == "dock" and not dock:
                continue
            self._divider.position = (x, 0)
            self._divider.width = DIVIDER_WIDTH
            self._divider.height = height
            self._divider.color = ACTIVE_DIVIDER_COLOR if side == active else DIVIDER_COLOR
            self._divider.draw()

    def _draw_heading(self, title, x, top, width):
        self._heading.text = title
        text_width = (width - 2 * PANEL_MARGIN) * self.window.scale
        while self._heading.content_width > text_width and len(title) > 1:
            title = title[:-2] + "…" if title.endswith("…") else title[:-1] + "…"
            self._heading.text = title
        self._draw_label(self._heading, x + PANEL_MARGIN, top - HEADER_HEIGHT / 2)

    def _draw_stats(self, x, top, width, fps, model):
        button_x = x + width - STATS_BUTTON_WIDTH
        self._stats_button.position = (button_x, top)
        self._stats_button.draw()
        self._draw_heading(
            "Stats -" if self._stats_expanded else "Stats +", button_x, top + HEADER_HEIGHT, STATS_BUTTON_WIDTH
        )
        if not self._stats_expanded:
            self._stats_height = 0
            return

        scale = self.window.scale
        self._stats_label.width = round((width - 2 * PANEL_MARGIN) * scale)
        self._stats_label.text = (
            f"FPS\u00a0{fps:.1f}    Worlds\u00a0{model.world_count}    Bodies\u00a0{model.body_count}    "
            f"Shapes\u00a0{model.shape_count}    Joints\u00a0{model.joint_count}"
        )
        self._stats_height = int(np.ceil(self._stats_label.content_height / scale)) + 2 * STATS_PADDING
        self._stats_background.position = (x, top - self._stats_height)
        self._stats_background.width = width
        self._stats_background.height = self._stats_height
        self._stats_background.draw()
        self._draw_label(self._stats_label, x + PANEL_MARGIN, top - STATS_PADDING)

    def _draw_axes(self, origin, endpoints, depths):
        for index in np.argsort(depths):
            end = endpoints[index]
            color = AXIS_COLORS[index]
            self._axis_line.position = tuple(origin)
            self._axis_line.x2, self._axis_line.y2 = end
            self._axis_line.color = color
            self._axis_line.draw()
            direction = end - origin
            length = np.linalg.norm(direction)
            label_pos = end + (9 * direction / length if length >= 4 else (9, -9))
            self._axis_label.text = "XYZ"[index]
            self._axis_label.color = (*color, 255)
            self._draw_label(self._axis_label, *label_pos)

    def _draw_orientation(self, frame, scene_x, width, height, selection):
        from omnigibson.render_backends.warp_renderer.ray_tracer import look_at_rotation

        pos = self.camera["pos"]
        rotation = look_at_rotation(pos, self.camera["look_at"], self.camera["up"])
        corner = np.array((scene_x + 48, 48))
        self._draw_axes(corner, corner + 28 * rotation[:, :2], rotation[:, 2])
        if selection is None:
            return

        center, axes = selection
        view_center = (center - pos) @ rotation
        depth = -view_center[2]
        if depth <= 0:
            return
        frame_height, frame_width = frame.shape[:2]
        left, bottom, display_width, display_height = self._frame_bounds(
            frame_width, frame_height, scene_x, 0, width, height
        )
        focal = display_height / (2 * np.tan(np.radians(self.camera["fov"]) / 2))
        principal = np.array((left + display_width / 2, bottom + display_height / 2))
        origin = principal + focal * view_center[:2] / depth
        if not (left <= origin[0] < left + display_width and bottom <= origin[1] < bottom + display_height):
            return
        lengths = np.linalg.norm(axes, axis=1, keepdims=True)
        unit_axes = axes / np.where(lengths > 0, lengths, 1)
        endpoints = view_center + min(40 / focal, 0.25) * depth * (unit_axes @ rotation)
        screen_endpoints = principal - focal * endpoints[:, :2] / endpoints[:, 2:3]
        self._draw_axes(origin, screen_endpoints, endpoints[:, 2])

    def draw(self, frame, fps, model, selection=None):
        self.window.switch_to()
        self._prepare_display()
        self.window.clear()
        scene_x, width, height = self._scene_bounds()
        dock, sidebar = self._panel_widths()
        ui_height = self.ui_height
        self._draw_frame(frame, scene_x, 0, width, height)
        self._draw_orientation(frame, scene_x, width, height, selection)
        self.sidebar_background.width = sidebar
        self.sidebar_background.height = ui_height
        self.sidebar_background.draw()
        if self.stage_browser is None:
            self._draw_heading("Stage", 0, ui_height, sidebar)
        else:
            self.stage_browser.draw(0, sidebar, ui_height, self._draw_heading)
        if dock:
            dock_x = self.ui_width - dock
            self.dock_background.position = (dock_x, 0)
            self.dock_background.width = dock
            self.dock_background.height = ui_height
            self.dock_background.draw()
            self._draw_heading("Robot cameras", dock_x, ui_height, dock)
            top = ui_height - HEADER_HEIGHT
            for index, (camera_frame, cell_height) in enumerate(
                zip(self.camera_frames, self._feed_heights(), strict=True)
            ):
                title = self.camera_names[index] if index < len(self.camera_names) else f"Camera {index + 1}"
                self._draw_heading(title, dock_x, top, dock)
                bottom = top - cell_height
                self._draw_frame(
                    camera_frame,
                    dock_x + PANEL_MARGIN,
                    bottom + PANEL_MARGIN,
                    dock - 2 * PANEL_MARGIN,
                    max(1, cell_height - HEADER_HEIGHT - PANEL_MARGIN),
                )
                top = bottom - DIVIDER_WIDTH
                if index < len(self.camera_frames) - 1:
                    active = (
                        self._divider_drag[0] == "feeds"
                        if self._divider_drag
                        else self._feed_divider_at(*self._pointer)
                    )
                    self._divider.position = (dock_x, top)
                    self._divider.width = dock
                    self._divider.height = DIVIDER_WIDTH
                    self._divider.color = ACTIVE_DIVIDER_COLOR if active else DIVIDER_COLOR
                    self._divider.draw()
        self.scene_header.position = (scene_x, height)
        self.scene_header.width = width
        self.scene_header.draw()
        self._draw_heading("Scene view", scene_x, ui_height, width - STATS_BUTTON_WIDTH)
        self._draw_stats(scene_x, height, width, fps, model)
        self.reset_button.draw()
        self._draw_label(self.reset_label, self.reset_button.x + BUTTON_WIDTH / 2, PANEL_MARGIN + BUTTON_HEIGHT / 2)
        self._draw_pane_borders(dock, scene_x, width, sidebar)
        self.window.flip()
