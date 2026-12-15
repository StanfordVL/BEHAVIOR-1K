from omnigibson.render_backends.base import RenderBackend


class NullRenderBackend(RenderBackend):
    # The standalone recording tools read visual shapes from the physics model.
    requires_physics_visual_shapes = True

    def render(self):
        pass

    def set_keyboard_callback(self, callback):
        # There is no window to subscribe to when rendering is disabled.
        pass

    def create_camera_resource(self, prim_path, resolution, force_new=False):
        raise NotImplementedError("NullRenderBackend does not render; this should be unreachable.")

    def destroy_camera_resource(self, camera_resource):
        raise NotImplementedError("NullRenderBackend does not render; this should be unreachable.")

    def create_annotator(self, raw_modality_name):
        raise NotImplementedError("NullRenderBackend does not render; this should be unreachable.")

    def attach_modality(self, annotator, camera_resource):
        raise NotImplementedError("NullRenderBackend does not render; this should be unreachable.")

    def detach_modality(self, annotator, camera_resource):
        raise NotImplementedError("NullRenderBackend does not render; this should be unreachable.")

    def get_modality_data(self, annotator, device=None):
        raise NotImplementedError("NullRenderBackend does not render; this should be unreachable.")
