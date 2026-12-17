import os

import omnigibson.lazy as lazy
from omnigibson.macros import gm
from omnigibson.render_backends.newton_viewer_backend import NewtonViewerRenderBackend


class GLRenderBackend(NewtonViewerRenderBackend):
    """
    Rasterized rendering through Newton's ``ViewerGL``.
    """

    def _create_viewer(self, width, height, *, headless=True):
        # ViewerGL's headless flag only hides its window, which still needs an X display. Without one, pyglet can
        # only create a GL context through EGL, and it has to be told before pyglet.window is first imported.
        if gm.HEADLESS and not os.environ.get("DISPLAY"):
            lazy.pyglet.options["headless"] = True
        viewer_gl = lazy.newton.viewer.ViewerGL
        # A live ViewerGL disables Pyglet's event queue globally. Queue resize events while any new window
        # initializes. Newton switches back to immediate dispatch when it finishes setting up a live window.
        window_type = lazy.pyglet.window.Window
        event_queue_enabled = window_type._enable_event_queue
        viewer = None
        try:
            window_type._enable_event_queue = True
            viewer = viewer_gl(width=width, height=height, headless=headless)
        finally:
            if headless or viewer is None:
                window_type._enable_event_queue = event_queue_enabled
        if not headless:
            # Closing the previous window can leave the shared event loop marked as exited.
            lazy.pyglet.app.event_loop.has_exit = False
        return viewer

    def _window_for_viewer(self, viewer):
        return viewer.renderer.window

    def _rebind_viewer(self, viewer, model):
        # Rebind rather than close and rebuild: once a process's first ViewerGL is closed, every ViewerGL built after
        # it renders all-black frames, with no error.
        viewer.set_model(model)
        return viewer
