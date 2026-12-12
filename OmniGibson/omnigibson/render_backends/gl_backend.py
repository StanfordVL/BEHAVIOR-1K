import omnigibson.lazy as lazy
from omnigibson.render_backends.newton_viewer_backend import NewtonViewerRenderBackend


class GLRenderBackend(NewtonViewerRenderBackend):
    """
    Rasterized rendering through Newton's ``ViewerGL``.
    """

    def _create_viewer(self, width, height, *, headless=True):
        viewer_gl = lazy.newton.viewer.ViewerGL
        if not headless:
            return viewer_gl(width=width, height=height, headless=False)

        # A live ViewerGL disables Pyglet's event queue globally. Queue resize events until the offscreen window
        # finishes initializing, then restore the live viewer's event handling.
        window_type = lazy.pyglet.window.Window
        event_queue_enabled = window_type._enable_event_queue
        try:
            window_type._enable_event_queue = True
            return viewer_gl(width=width, height=height, headless=True)
        finally:
            window_type._enable_event_queue = event_queue_enabled

    def _window_for_viewer(self, viewer):
        return viewer.renderer.window

    def _rebind_viewer(self, viewer, model):
        # Rebind rather than close and rebuild: once a process's first ViewerGL is closed, every ViewerGL built after
        # it renders all-black frames, with no error.
        viewer.set_model(model)
        return viewer
