"""Browse the USD stage and inspect the selected prim in the Warp viewer.

The tree follows the composed stage, including children of USD instances.
Properties show the authored values for the selected prim without editing the stage.
"""

from functools import lru_cache
from time import monotonic

from omnigibson import lazy

ROW_HEIGHT = 30
HEADER_HEIGHT = 32
FOOTER_HEIGHT = 54
MARGIN = 10
TREE_INDENT = 16
EXPAND_WIDTH = 26


class StageBrowser:
    def __init__(self, stage, viewer):
        import pyglet

        self.stage = stage
        self._viewer = viewer
        self.selected = None
        self.pending_selection = None
        self._expanded = {"/World"}
        self._last_tree_click = (None, 0.0)
        self._rows = ()
        self._dirty = True
        self._properties_dirty = True
        self._tree_scroll = self._properties_scroll = 0
        self._properties = ()
        self._wrapped = ()
        self._wrapped_width = None
        self._notice = lazy.pxr.Tf.Notice.Register(lazy.pxr.Usd.Notice.ObjectsChanged, self._on_stage_change, stage)
        self._background = pyglet.shapes.Rectangle(0, 0, 0, 0)
        self._arrow = pyglet.shapes.Triangle(0, 0, 0, 0, 0, 0, color=(195, 205, 220))
        self._label = pyglet.text.Label("", anchor_y="center", font_size=16)
        self._fit = lru_cache(maxsize=512)(self._fit_text)

    def close(self):
        self._notice.Revoke()
        self._fit.cache_clear()

    def _on_stage_change(self, notice, stage):
        resynced = notice.GetResyncedPaths()
        self._dirty |= any(path.IsPrimPath() or path.IsAbsoluteRootPath() for path in resynced)
        if self.selected:
            self._properties_dirty |= self._dirty or any(
                str(path.GetPrimPath()) == self.selected for path in (*resynced, *notice.GetChangedInfoOnlyPaths())
            )

    def _refresh_tree(self):
        if not self._dirty:
            return
        usd = lazy.pxr.Usd
        predicate = usd.TraverseInstanceProxies(usd.PrimDefaultPredicate)
        rows = []

        def visit(parent, depth):
            for prim in parent.GetFilteredChildren(predicate):
                path = str(prim.GetPath())
                has_children = bool(prim.GetFilteredChildren(predicate))
                rows.append((path, prim.GetName(), depth, has_children))
                if has_children and path in self._expanded:
                    visit(prim, depth + 1)

        visit(self.stage.GetPseudoRoot(), 0)
        self._rows = rows
        self._dirty = False

    def select(self, path, *, reveal=False, height=0):
        if path != self.selected:
            self.selected = path
            self._properties_scroll = 0
            self._properties_dirty = True
        if reveal and path:
            parent = path.rpartition("/")[0]
            while parent:
                self._expanded.add(parent)
                parent = parent.rpartition("/")[0]
            self._dirty = True
            self._refresh_tree()
            count = self._limits(height)[2]
            for index, (row_path, *_) in enumerate(self._rows):
                if row_path == path:
                    self._tree_scroll = max(0, min(index, max(index - count + 1, self._tree_scroll)))
                    break

    def _refresh_properties(self):
        if not self._properties_dirty:
            return
        self._properties_dirty = False
        self._wrapped_width = None
        self._properties = ()
        prim = self.stage.GetPrimAtPath(self.selected) if self.selected else None
        if not prim:
            return
        properties = [f"Path  {self.selected}", f"Type  {prim.GetTypeName() or '(untyped)'}"]
        for prop in prim.GetAuthoredProperties():
            if isinstance(prop, lazy.pxr.Usd.Attribute):
                type_name = str(prop.GetTypeName())
                value = type_name if type_name.endswith("[]") else prop.Get()
            else:
                targets = prop.GetTargets()
                value = ", ".join(map(str, targets)) if len(targets) <= 4 else f"{len(targets)} targets"
            properties.append(f"{prop.GetName()}  {value if value is not None else '—'}")
        self._properties = tuple(properties)

    @staticmethod
    def _limits(height):
        top = height - HEADER_HEIGHT
        split = FOOTER_HEIGHT + int(0.45 * (top - FOOTER_HEIGHT))
        tree_count = (top - split) // ROW_HEIGHT
        properties_count = (split - HEADER_HEIGHT - FOOTER_HEIGHT) // ROW_HEIGHT
        return top, split, tree_count, properties_count

    def press(self, x, y, width, height):
        top, split, tree_count, _ = self._limits(height)
        previous_path, previous_time = self._last_tree_click
        self._last_tree_click = (None, 0.0)
        if split <= y < top:
            self._refresh_tree()
            row = int((top - y) // ROW_HEIGHT)
            index = self._tree_scroll + row
            if row < tree_count and index < len(self._rows):
                path, _, depth, has_children = self._rows[index]
                indent = min(depth * TREE_INDENT, width - 90)
                on_arrow = x < MARGIN + indent + EXPAND_WIDTH
                now = monotonic()
                double_click = previous_path == path and now - previous_time < 0.4
                if has_children and (on_arrow or double_click):
                    self._expanded.symmetric_difference_update((path,))
                    self._dirty = True
                if not has_children or not on_arrow:
                    self.pending_selection = path
                    if has_children and not double_click:
                        self._last_tree_click = (path, now)

    def scroll(self, y, delta, width, height):
        top, split, tree_count, properties_count = self._limits(height)
        if split <= y < top:
            self._refresh_tree()
            self._tree_scroll = self._scroll(self._tree_scroll, delta, len(self._rows), tree_count)
        elif FOOTER_HEIGHT <= y < split - HEADER_HEIGHT:
            lines = self._property_lines(width)
            self._properties_scroll = self._scroll(self._properties_scroll, delta, len(lines), properties_count)

    @staticmethod
    def _scroll(offset, delta, length, count):
        return max(0, min(offset - int(delta) * 3, length - count))

    def _rect(self, x, y, width, height, color):
        self._background.position = (x, y)
        self._background.width = width
        self._background.height = height
        self._background.color = color
        self._background.draw()

    def _fit_text(self, text, width):
        self._label.text = text
        if self._label.content_width <= width:
            return text
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            self._label.text = text[:middle] + "…"
            if self._label.content_width <= width:
                low = middle
            else:
                high = middle - 1
        return text[:low] + "…"

    def _draw_arrow(self, x, y, expanded):
        self._arrow.position = (x, y + 5)
        if expanded:
            self._arrow.x2, self._arrow.y2 = x + 12, y + 5
            self._arrow.x3, self._arrow.y3 = x + 6, y - 3
        else:
            self._arrow.x2, self._arrow.y2 = x, y - 5
            self._arrow.x3, self._arrow.y3 = x + 9, y
        self._arrow.draw()

    def _text(self, text, x, y, width, color=(240, 244, 252, 255)):
        if width < 14:
            return
        self._label.text = self._fit(text, round(width * self._viewer.window.scale))
        self._label.color = color
        self._viewer._draw_label(self._label, x, y)

    def _property_lines(self, width):
        scale = self._viewer.window.scale
        dpi = round(96 * scale)
        if self._label.dpi != dpi:
            self._label.dpi = dpi
            self._fit.cache_clear()
            self._wrapped_width = None
        self._refresh_properties()
        if width == self._wrapped_width:
            return self._wrapped
        lines = []
        available = round((width - 2 * MARGIN) * scale)
        for value in self._properties or ("Select a prim to inspect it",):
            while value:
                fitted = self._fit(value, available)
                if fitted == value:
                    lines.append(value)
                    break
                length = len(fitted) - 1
                lines.append(value[:length])
                value = value[length:]
        self._wrapped = lines
        self._wrapped_width = width
        return self._wrapped

    def draw(self, x, width, height, draw_heading):
        top, split, tree_count, properties_count = self._limits(height)
        self._rect(x, top, width, HEADER_HEIGHT, (37, 43, 53))
        draw_heading("Stage", x, height, width)
        properties = self._property_lines(width)
        self._refresh_tree()
        self._tree_scroll = self._scroll(self._tree_scroll, 0, len(self._rows), tree_count)
        for index, (path, name, depth, has_children) in enumerate(
            self._rows[self._tree_scroll : self._tree_scroll + tree_count]
        ):
            bottom = top - (index + 1) * ROW_HEIGHT
            if path == self.selected:
                self._rect(x + 1, bottom, width - 2, ROW_HEIGHT, (58, 79, 106))
            indent = min(depth * TREE_INDENT, width - 90)
            text_x = MARGIN + indent + EXPAND_WIDTH
            if has_children:
                self._draw_arrow(x + MARGIN + indent + 6, bottom + ROW_HEIGHT / 2, path in self._expanded)
            self._text(name, x + text_x, bottom + ROW_HEIGHT / 2, width - text_x - MARGIN)
        self._rect(x, split - HEADER_HEIGHT, width, HEADER_HEIGHT, (37, 43, 53))
        draw_heading("Properties", x, split, width)
        self._properties_scroll = self._scroll(self._properties_scroll, 0, len(properties), properties_count)
        for index, value in enumerate(properties[self._properties_scroll : self._properties_scroll + properties_count]):
            self._text(value, x + MARGIN, split - HEADER_HEIGHT - (index + 0.5) * ROW_HEIGHT, width - 2 * MARGIN)
