import gymnasium as gym
import numpy as np
import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.macros import gm
from omnigibson.sensors.sensor_base import BaseSensor
from omnigibson.systems.system_base import get_all_system_names
from omnigibson.utils.constants import (
    MAX_CLASS_COUNT,
    MAX_INSTANCE_COUNT,
    MAX_VIEWER_SIZE,
    semantic_class_id_to_name,
    semantic_class_name_to_id,
)
from omnigibson.utils.numpy_utils import NumpyTypes
from omnigibson.utils.python_utils import assert_valid_key, classproperty
from omnigibson.utils.ui_utils import create_module_logger, dock_window
from omnigibson.utils.vision_utils import Remapper

# Create module logger
log = create_module_logger(module_name=__name__)


class VisionSensor(BaseSensor):
    """
    Vision sensor that handles a variety of modalities, including:

        - RGB (normal)
        - Depth (normal, linear)
        - Normals
        - Segmentation (semantic, instance)
        - Optical flow
        - 2D Bounding boxes (tight, loose)
        - 3D Bounding boxes
        - Camera state

    Args:
        relative_prim_path (str): Scene-local prim path of the Sensor to encapsulate or create.
        name (str): Name for the object. Names need to be unique per scene.
        modalities (str or list of str): Modality(s) supported by this sensor. Default is "rgb". "all" will enable all
            Otherwise, valid options should be part of cls.all_modalities.
            For this vision sensor, this includes any of:
                {rgb, depth, depth_linear, normal, seg_semantic, seg_instance, flow, bbox_2d_tight,
                bbox_2d_loose, bbox_3d, camera_params}
        enabled (bool): Whether this sensor should be enabled by default
        noise (None or BaseSensorNoise): If specified, sensor noise model to apply to this sensor.
        load_config (None or dict): If specified, should contain keyword-mapped values that are relevant for
            loading this sensor's prim at runtime.
        image_height (int): Height of generated images, in pixels
        image_width (int): Width of generated images, in pixels
        focal_length (float): Focal length to set
        focus_distance (float): Focus distance to set
        fstop (float): fStop value to set
        horizontal_aperture (float): Horizontal aperture to set
        clipping_range (2-tuple): (min, max) viewing range of this vision sensor
        viewport_name (None or str): If specified, will link this camera to the specified viewport, overriding its
            current camera. Otherwise, creates a new viewport if not in headless mode and links this camera to it.
    """

    ALL_MODALITIES = (
        "rgb",
        "depth",
        "depth_linear",
        "normal",
        "seg_semantic",  # Semantic segmentation shows the category each pixel belongs to
        "seg_instance",  # Instance segmentation shows the name of the object each pixel belongs to
        "seg_instance_id",  # Instance ID segmentation shows the prim path of the visual mesh each pixel belongs to
        "flow",
        "bbox_2d_tight",
        "bbox_2d_loose",
        "bbox_3d",
        "camera_params",
        "pointcloud",
    )

    RAW_SENSOR_TYPES = dict(
        rgb="rgb",
        depth="distance_to_camera",
        depth_linear="distance_to_image_plane",
        normal="normals",
        # Semantic segmentation shows the category each pixel belongs to
        seg_semantic="semantic_segmentation",
        # Instance segmentation shows the name of the object each pixel belongs to
        seg_instance="instance_segmentation",
        # Instance ID segmentation shows the prim path of the visual mesh each pixel belongs to
        seg_instance_id="instance_id_segmentation",
        flow="motion_vectors",
        bbox_2d_tight="bounding_box_2d_tight",
        bbox_2d_loose="bounding_box_2d_loose",
        bbox_3d="bounding_box_3d",
        camera_params="camera_params",
        pointcloud="pointcloud",
    )

    # Documentation for the different types of segmentation for particle systems:
    # - Cloth (e.g. `dishtowel`):
    #   - semantic: all shows up under one semantic label (e.g. `"4207839377": "dishtowel"`)
    #   - instance: entire cloth shows up under one label (e.g. `"87": "dishtowel_0"`)
    #   - instance id: entire cloth shows up under one label (e.g. `"31": "/World/dishtowel_0/base_link_cloth"`)
    # - MicroPhysicalParticleSystem - FluidSystem (e.g. `water`):
    #   - semantic: all shows up under one semantic label (e.g. `"3330677804": "water"`)
    #   - instance: all shows up under one instance label (e.g. `"21": "water"`)
    #   - instance id: all shows up under one instance ID label (e.g. `"36": "water"`)
    # - MicroPhysicalParticleSystem - GranularSystem (e.g. `sesame seed`):
    #   - semantic: all shows up under one semantic label (e.g. `"2975304485": "sesame_seed"`)
    #   - instance: all shows up under one instance label (e.g. `"21": "sesame_seed"`)
    #   - instance id: all shows up under one instance ID label (e.g. `"36": "sesame_seed"`)
    # - MacroPhysicalParticleSystem (e.g. `diced__carrot`):
    #   - semantic: all shows up under one semantic label (e.g. `"2419487146": "diced__carrot"`)
    #   - instance: all shows up under one instance label (e.g. `"21": "diced__carrot"`)
    #   - instance id: all shows up under one instance ID label (e.g. `"36": "diced__carrot"`)
    # - MacroVisualParticleSystem (e.g. `stain`):
    #   - semantic: all shows up under one semantic label (e.g. `"884110082": "stain"`)
    #   - instance: all shows up under one instance label (e.g. `"21": "stain"`)
    #   - instance id: all shows up under one instance ID label (e.g. `"36": "stain"`)

    # Persistent dictionary of sensors, mapped from prim_path to sensor
    SENSORS = dict()

    SEMANTIC_REMAPPER = Remapper()
    INSTANCE_REMAPPER = Remapper()
    INSTANCE_ID_REMAPPER = Remapper()
    INSTANCE_REGISTRY = {0: "background", 1: "unlabelled"}
    INSTANCE_ID_REGISTRY = {0: "background"}

    # Counter bumped whenever a semantic label is authored at runtime. On Isaac Sim 6.0, semantic
    # labels added after a render product's annotators are attached never get registered into the existing
    # render products' instance mappings (idToLabels), so then the results are unlabeled. Each
    # sensor tracks the version it last synced to and refreshes its render product when it falls behind.
    # See _refresh_semantic_instance_mapping for the workaround.
    _SEMANTIC_LABELS_VERSION = 0

    def __init__(
        self,
        relative_prim_path,
        name,
        modalities=["rgb"],
        enabled=True,
        noise=None,
        load_config=None,
        image_height=128,
        image_width=128,
        focal_length=17.0,  # Default 17.0 since this is roughly the human eye focal length
        focus_distance=0.0,
        fstop=0.0,
        horizontal_aperture=20.995,
        clipping_range=(0.001, 10000000.0),
        viewport_name=None,
    ):
        # Create load config from inputs
        load_config = dict() if load_config is None else load_config
        load_config["image_height"] = image_height
        load_config["image_width"] = image_width
        load_config["focal_length"] = focal_length
        load_config["focus_distance"] = focus_distance
        load_config["fstop"] = fstop
        load_config["horizontal_aperture"] = horizontal_aperture
        load_config["clipping_range"] = clipping_range
        load_config["viewport_name"] = viewport_name

        # Create variables that will be filled in later at runtime
        self._viewport = None  # Viewport from which to grab data
        self._annotators = {}  # Not None, so remove() works on a never-initialized sensor
        self._render_product = None
        self._image_height = image_height  # used when viewport is not created
        self._image_width = image_width  # used when viewport is not created
        self._semantic_labels_version = 0  # Version of the semantic labels this sensor's annotators last synced to

        assert {key for key in self.raw_sensor_types.keys() if key != "camera_params"} == set(self.all_modalities), (
            "VisionSensor.RAW_SENSOR_TYPES must have the same keys as VisionSensor.ALL_MODALITIES!"
        )

        if modalities == "all":
            modalities = self.all_modalities
        else:
            modalities = set([modalities]) if isinstance(modalities, str) else set(modalities)

        # 1) seg_instance and seg_instance_id require seg_semantic to be enabled (for rendering particle systems)
        # 2) bounding box observations require seg_semantic to be enabled (for remapping bounding box semantic IDs)
        semantic_dependent_modalities = {"seg_instance", "seg_instance_id", "bbox_2d_loose", "bbox_2d_tight", "bbox_3d"}
        # if any of the semantic dependent modalities are enabled, then seg_semantic must be enabled
        if semantic_dependent_modalities.intersection(modalities) and "seg_semantic" not in modalities:
            modalities.add("seg_semantic")

        # Run super method
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            modalities=modalities,
            enabled=enabled,
            noise=noise,
            load_config=load_config,
        )

    def _load(self):
        # Define a new camera prim at the current stage
        # Note that we can't use og.sim.stage here because the vision sensors get loaded first
        with og.sim.editing_usd():
            stage = og.sim.render_backend.get_stage()
            return lazy.pxr.UsdGeom.Camera.Define(stage, self.prim_path).GetPrim()

    def _post_load(self):
        # run super first
        super()._post_load()

        # Add this sensor to the list of global sensors
        self.SENSORS[self.prim_path] = self

        resolution = (self._load_config["image_width"], self._load_config["image_height"])
        self._image_width, self._image_height = resolution

        if og.sim.render_backend.supports_camera_capture:
            with og.sim.editing_usd():
                self._render_product = og.sim.render_backend.create_camera_resource(self.prim_path, resolution)

        if og.sim.render_backend.supports_viewport:
            # Create a new viewport to link to this camera or link to a pre-existing one
            viewport_name = self._load_config["viewport_name"]
            should_create_viewport = viewport_name is not None or not gm.HEADLESS
            viewport = None
            if should_create_viewport and viewport_name is not None:
                vp_names_to_handles = {
                    vp.name: vp for vp in lazy.omni.kit.viewport.window.get_viewport_window_instances()
                }
                assert_valid_key(key=viewport_name, valid_keys=vp_names_to_handles, name="viewport name")
                viewport = vp_names_to_handles[viewport_name]
            elif should_create_viewport:
                with og.sim.editing_usd():
                    viewport = lazy.omni.kit.viewport.utility.create_viewport_window()
                # Take a render step to make sure the viewport is generated before docking it
                og.sim.render()
                # Grab the newly created viewport and dock it to the GUI
                # The first viewport is always the "main" global camera, and any additional cameras are auxiliary views
                # These auxiliary views will be stacked in a single column
                # Thus, the first auxiliary viewport should be generated to the left of the main dockspace, and any
                # subsequent viewports should be equally spaced according to the number of pre-existing auxiliary views
                n_auxiliary_sensors = len(self.SENSORS) - 1
                if n_auxiliary_sensors == 1:
                    # This is the first auxiliary viewport, dock to the left of the main dockspace
                    dock_window(
                        space=lazy.omni.ui.Workspace.get_window("DockSpace"),
                        name=viewport.name,
                        location=lazy.omni.ui.DockPosition.LEFT,
                        ratio=0.25,
                    )
                elif n_auxiliary_sensors > 1:
                    # This is any additional auxiliary viewports, dock equally-spaced in the auxiliary column
                    # We also need to re-dock any prior viewports!
                    for i in range(2, n_auxiliary_sensors + 1):
                        dock_window(
                            space=lazy.omni.ui.Workspace.get_window(f"Viewport {i - 1}"),
                            name=f"Viewport {i}",
                            location=lazy.omni.ui.DockPosition.BOTTOM,
                            ratio=(1 + n_auxiliary_sensors - i) / (2 + n_auxiliary_sensors - i),
                        )

            self._viewport = viewport
            if self._viewport is not None:
                # Link the camera and viewport together
                self._viewport.viewport_api.set_active_camera(self.prim_path)

                # Requires 4 render updates to propagate changes
                for i in range(4):
                    og.sim.render()

                # Set the viewer size (requires taking one render step afterwards)
                self._viewport.viewport_api.set_texture_resolution(resolution)

        # Also update relevant camera params from load config
        self.focal_length = self._load_config["focal_length"]
        self.focus_distance = self._load_config["focus_distance"]
        self.fstop = self._load_config["fstop"]
        self.horizontal_aperture = self._load_config["horizontal_aperture"]
        self.clipping_range = self._load_config["clipping_range"]

        # Requires 4 render updates to propagate changes
        for i in range(4):
            og.sim.render()

    def _initialize(self):
        # Run super first
        super()._initialize()

        self._annotators = {modality: None for modality in self._modalities}

        # Initialize sensors
        self.initialize_sensors(names=self._modalities)
        for _ in range(4):
            og.sim.render()

        # Annotators attached above build their instance mapping from scratch, so they are synced to all
        # semantic labels authored up to this point
        self._semantic_labels_version = VisionSensor._SEMANTIC_LABELS_VERSION

    def initialize_sensors(self, names):
        """Initializes a raw sensor in the simulation.

        Args:
            names (str or list of str): Name of the raw sensor(s) to initialize.
                If they are not part of self.raw_sensor_types' keys, we will simply pass over them
        """
        names = {names} if isinstance(names, str) else set(names)
        for name in names:
            self._add_modality_to_backend(modality=name)

    def _get_obs(self):
        # Make sure we're initialized
        assert self.initialized, "Cannot grab vision observations without first initializing this VisionSensor!"

        if not og.sim.render_backend.supports_camera_capture:
            raise NotImplementedError(
                "Vision sensor observations require a render backend with camera-capture support, which the "
                "current render backend does not have."
            )

        # Run super first to grab any upstream obs
        obs, info = super()._get_obs()

        # If semantic labels were authored after our annotators were attached, the annotators' idToLabels
        # mappings are stale and the newly-labeled prims would come back UNLABELLED, so refresh first
        if self._semantic_labels_version != VisionSensor._SEMANTIC_LABELS_VERSION and any(
            self._is_semantic_modality(m) for m in self._modalities
        ):
            self._refresh_semantic_instance_mapping()

        # Reorder modalities to ensure that seg_semantic is always ran before seg_instance or seg_instance_id
        if "seg_semantic" in self._modalities:
            reordered_modalities = ["seg_semantic"] + [
                modality for modality in self._modalities if modality != "seg_semantic"
            ]
        else:
            reordered_modalities = self._modalities

        backend = og.sim.render_backend
        raw_sensor_types = self.raw_sensor_types
        raw_modalities = tuple(raw_sensor_types[modality] for modality in reordered_modalities)
        # Subclasses can customize annotator reads and preprocessing.
        if type(self) is VisionSensor:
            captured = backend.take_batched_camera_observation(self._render_product, raw_modalities)
            if captured is not None:
                for modality, raw_name in zip(reordered_modalities, raw_modalities, strict=True):
                    raw = captured[raw_name]
                    if isinstance(raw, dict):
                        obs[modality] = raw["data"]
                        self._remap_modality(modality, obs, info, raw)
                    else:
                        obs[modality] = raw
                return obs, info

        with backend.camera_observation(self._render_product, raw_modalities):
            for modality in reordered_modalities:
                if modality == "pointcloud":
                    raw_obs = og.sim.render_backend.get_modality_data(self._annotators[modality], device=og.sim.device)
                    # Pointcloud is a special case where we need to concatenate the point xyz coordinates with the rgb values
                    # Note: rgb values are in the range of [0, 255], xyz is in world frame
                    concatenated = np.concatenate([raw_obs["pointRgb"][:, :3], raw_obs["data"]], axis=1)
                    # Pad to match gym space dimensions (self.image_height * self.image_width)
                    target_rows = self.image_height * self.image_width
                    if concatenated.shape[0] < target_rows:
                        pad_width = ((0, target_rows - concatenated.shape[0]), (0, 0))
                        obs[modality] = np.pad(concatenated, pad_width, mode="constant", constant_values=0)
                    else:
                        obs[modality] = concatenated

                    obs[modality] = self._preprocess_obs_for_device(obs[modality], modality)
                else:
                    raw_obs, obs[modality] = self._fetch_and_preprocess_modality(modality)

                if self._is_semantic_modality(modality):
                    self._remap_modality(modality, obs, info, raw_obs)
        return obs, info

    def _fetch_and_preprocess_modality(self, modality):
        """
        Fetches raw annotator data for @modality (any modality except "pointcloud", which has its own fetch path)
        and applies the device-specific preprocessing. Used both for the initial fetch and for the empty-buffer
        retry in _get_obs.

        Args:
            modality (str): Name of the modality to fetch

        Returns:
            2-tuple:
                - dict or array: Raw annotator output, as returned by the annotator's get_data()
                - th.Tensor or array: Device-preprocessed observation for this modality
        """
        raw_obs = og.sim.render_backend.get_modality_data(self._annotators[modality], device=og.sim.device)
        obs_value = raw_obs["data"] if isinstance(raw_obs, dict) else raw_obs

        # Right after the render product is destroyed and recreated (see _recreate_render_product), Replicator's
        # backing AOVs / instance mappings can take a few frames to catch up, so the first few reads can come back
        # stale: an image-shaped modality may report the wrong shape, and a semantic modality's idToLabels mapping
        # may come back empty even though the scene has labeled prims in view. Render a few more frames and retry
        # until the data looks valid.
        for _ in range(4):
            if not self._is_stale_obs(modality, raw_obs, obs_value):
                break
            og.sim.render()
            raw_obs = og.sim.render_backend.get_modality_data(self._annotators[modality], device=og.sim.device)
            obs_value = raw_obs["data"] if isinstance(raw_obs, dict) else raw_obs

        return raw_obs, self._preprocess_obs_for_device(obs_value, modality)

    def _is_stale_obs(self, modality, raw_obs, obs_value):
        """
        Checks whether a freshly-fetched observation for @modality looks like it was read before Replicator caught
        up to a render product recreation (see _recreate_render_product), as opposed to a legitimate reading (e.g.
        genuinely zero bounding boxes because nothing is in view).

        Args:
            modality (str): Name of the modality @raw_obs / @obs_value belongs to
            raw_obs (dict or array): Raw annotator output, as returned by the annotator's get_data()
            obs_value (th.Tensor or array): Extracted observation value (raw_obs["data"] if @raw_obs is a dict)

        Returns:
            bool: Whether this observation should be re-fetched after another render
        """
        if self._is_semantic_modality(modality):
            # A freshly-rebuilt instance mapping is never truly empty -- every scene has at least one labeled prim
            # (e.g. the floor) in view of a sensibly-posed camera, so an empty mapping means Replicator hasn't
            # caught up yet.
            return len(raw_obs["info"]["idToLabels"]) == 0
        elif modality not in ("pointcloud", "camera_params"):
            return obs_value.shape[0] != self.image_height or obs_value.shape[1] != self.image_width
        else:
            return False

    def _preprocess_obs_for_device(self, obs_value, modality):
        """
        Applies the device-specific preprocessing to an already-extracted observation value for @modality.

        Args:
            obs_value (th.Tensor or array): Observation value to preprocess
            modality (str): Name of the modality @obs_value belongs to

        Returns:
            th.Tensor or array: Device-preprocessed observation
        """
        if og.sim.device == "cpu":
            return self._preprocess_cpu_obs(obs_value, modality)
        elif "cuda" in og.sim.device:
            return self._preprocess_gpu_obs(obs_value, modality)
        else:
            raise ValueError(f"Unsupported device {og.sim.device}")

    @staticmethod
    def _is_semantic_modality(modality):
        """
        Args:
            modality (str): Name of the modality to check

        Returns:
            bool: Whether @modality is a segmentation or bounding-box modality, i.e. one whose observations carry
                a replicator idToLabels mapping that needs remapping (see _remap_modality) and can go stale (see
                mark_semantics_stale)
        """
        return "seg_" in modality or "bbox_" in modality

    @classmethod
    def mark_semantics_stale(cls):
        """
        Flags the replicator semantic instance mappings as stale, so that sensors refresh them before the
        next segmentation / bounding box read. Should be called whenever a semantic label is authored on a
        prim at runtime (handled by omnigibson.utils.vision_utils.add_semantic_label).
        """
        cls._SEMANTIC_LABELS_VERSION += 1

    def _refresh_semantic_instance_mapping(self):
        """
        Forces replicator to rebuild its semantic instance mappings (idToLabels).

        On Isaac Sim 6.0 / Kit 110, semantic labels authored after a render product's annotators are
        attached never get registered into the existing render products' instance mappings, so pixels of
        newly-labeled prims (e.g. particles generated at runtime) are reported as UNLABELLED. Freshly
        created render products build their mapping from scratch (and trigger a global rebuild that also
        updates other existing render products), so recreate our render product and re-attach all
        annotators, mirroring the flow used by the image_height / image_width setters.
        """
        self._recreate_render_product(self.image_width, self.image_height)
        self._semantic_labels_version = VisionSensor._SEMANTIC_LABELS_VERSION

    def _recreate_render_product(self, width, height):
        """
        Destroys the current render product and creates a new one at resolution (@width, @height), re-attaching
        all active annotators to it. Shared by the image_height / image_width setters and
        _refresh_semantic_instance_mapping, which all need to recreate the render product for different reasons.

        Args:
            width (int): Width of the new render product, in pixels
            height (int): Height of the new render product, in pixels
        """
        if not og.sim.render_backend.supports_camera_capture:
            return
        with og.sim.editing_usd():
            for annotator in self._annotators.values():
                if annotator is not None:
                    og.sim.render_backend.detach_modality(annotator, self._render_product)

            og.sim.render_backend.destroy_camera_resource(self._render_product)
            self._render_product = og.sim.render_backend.create_camera_resource(
                self.prim_path, (width, height), force_new=True
            )

            for annotator in self._annotators.values():
                if annotator is not None:
                    og.sim.render_backend.attach_modality(annotator, self._render_product)

        # Requires several renders for the new render product's data to propagate
        for _ in range(4):
            og.sim.render()

    def _preprocess_cpu_obs(self, obs, modality):
        # All segmentation modalities return uint32 numpy arrays on cpu, but PyTorch doesn't support it
        if "seg_" in modality:
            obs = obs.astype(NumpyTypes.INT64)  # Convert to int64 first to avoid overflow
        return th.from_numpy(obs) if "bbox_" not in modality else obs

    def _preprocess_gpu_obs(self, obs, modality):
        if isinstance(obs, th.Tensor):
            return obs
        # All segmentation modalities return uint32 warp arrays on gpu, but PyTorch doesn't support it
        if "seg_" in modality:
            obs = obs.view(lazy.warp.int32)
        return lazy.warp.to_torch(obs) if "bbox_" not in modality else obs

    def _remap_modality(self, modality, obs, info, raw_obs):
        id_to_labels = raw_obs["info"]["idToLabels"]
        image_keys = raw_obs.get("visible_ids")
        tables = raw_obs.get("label_tables")

        if tables is not None:
            obs[modality], info[modality] = self._remap_cached_segmentation(
                modality, obs[modality], id_to_labels, image_keys, tables, raw_obs.get("segmentation_batch")
            )
        elif modality == "seg_semantic":
            obs[modality], info[modality] = self._remap_semantic_segmentation(obs[modality], id_to_labels, image_keys)
        elif modality in ["seg_instance", "seg_instance_id"]:
            obs[modality], info[modality] = self._remap_instance_segmentation(
                obs[modality],
                id_to_labels,
                id=(modality == "seg_instance_id"),
                image_keys=image_keys,
            )
        elif "bbox" in modality:
            obs[modality], info[modality] = self._remap_bounding_box_semantic_ids(obs[modality], id_to_labels)
        else:
            raise ValueError(f"Unsupported modality {modality}")

    def _remap_cached_segmentation(self, modality, image, raw_labels, image_keys, tables, batch_view=None):
        """Reuse a lookup table for stable renderer IDs with the same scene and device."""
        instance = modality == "seg_instance"
        mesh_id = modality == "seg_instance_id"
        if instance:
            registry = VisionSensor.INSTANCE_REGISTRY
        elif mesh_id:
            registry = VisionSensor.INSTANCE_ID_REGISTRY
        else:
            registry = semantic_class_id_to_name()
        key = (modality, self.scene if instance else None, image.device)
        cached = tables.get(key)
        if cached is None or cached[0] is not registry:
            ids_by_label = {label: label_id for label_id, label in reversed(registry.items())}
            if instance or mesh_id:
                # The batched renderer shares these labels across all cameras.
                if instance and self.scene is not None:
                    labels = self._instance_labels_for_scene(raw_labels, tables)
                else:
                    labels = dict(self._iter_instance_labels(raw_labels.copy(), id=mesh_id))
                # Keep IDs allocated in the same order as the ordinary sensor path, including hidden labels.
                for label in labels.values():
                    if label not in ids_by_label:
                        label_id = len(registry)
                        registry[label_id] = label
                        ids_by_label[label] = label_id
            else:
                labels = self._preprocess_semantic_labels(raw_labels)
            ids = tuple(ids_by_label[labels[i]] for i in range(len(labels)))
            lookup = th.tensor(ids, dtype=th.int32, device=image.device)
            tables[key] = (registry, ids, lookup)
        else:
            _, ids, lookup = cached
        visible = sorted({ids[raw_id] for raw_id in image_keys})
        remapped = None
        if batch_view is not None:
            batch, view = batch_view
            if modality not in batch.remapped:
                raw = batch.images[self.raw_sensor_types[modality]]
                if instance:
                    rows = [tables.get((modality, scene, image.device)) for scene in batch.scenes]
                    if all(row is not None and row[0] is registry for row in rows):
                        lookups = th.stack([row[2] for row in rows])
                        batch.remapped[modality] = lookups.gather(1, raw.flatten(1).long()).view_as(raw)
                    else:
                        # Preserve first use registration order when a camera has no lookup yet.
                        batch.remapped[modality] = None
                else:
                    batch.remapped[modality] = lookup[raw]
            if batch.remapped[modality] is not None:
                remapped = batch.remapped[modality][view]
        if remapped is None:
            remapped = lookup[image]
        return remapped, {label_id: registry[label_id] for label_id in visible}

    def _preprocess_semantic_labels(self, id_to_labels):
        """
        Preprocess the semantic labels to feed into the remapper.

        Args:
            id_to_labels (dict): Dictionary of semantic IDs to class labels
        Returns:
            dict: Preprocessed dictionary of semantic IDs to class labels
        """
        replicator_mapping = {}
        for key, val in id_to_labels.items():
            key = int(key)
            replicator_mapping[key] = val["class"].lower()
            if "," in replicator_mapping[key]:
                # If there are multiple class names, grab the one that is a registered system
                # This happens with MacroVisual particles, e.g. {"11": {"class": "breakfast_table,stain"}}
                categories = [cat for cat in replicator_mapping[key].split(",") if cat in get_all_system_names()]
                assert len(categories) == 1, (
                    "There should be exactly one category that belongs to scene.system_registry"
                )
                replicator_mapping[key] = categories[0]

            assert replicator_mapping[key] in semantic_class_id_to_name().values(), (
                f"Class {val['class']} does not exist in the semantic class name to id mapping!"
            )
        return replicator_mapping

    def _remap_semantic_segmentation(self, img, id_to_labels, image_keys=None):
        """
        Remap the semantic segmentation image to the class IDs defined in semantic_class_name_to_id().
        Also, correct the id_to_labels input with the labels from semantic_class_name_to_id() and return it.

        Args:
            img (th.Tensor): Semantic segmentation image to remap
            id_to_labels (dict): Dictionary of semantic IDs to class labels
            image_keys (list[int] or None): Visible IDs computed by the renderer, if available
        Returns:
            th.Tensor: Remapped semantic segmentation image
            dict: Corrected id_to_labels dictionary
        """
        replicator_mapping = self._preprocess_semantic_labels(id_to_labels)

        if image_keys is None:
            image_keys = th.unique(img).tolist()
        if not set(image_keys).issubset(replicator_mapping):
            log.debug(
                "Some semantic IDs in the image are not in the id_to_labels mapping. This is a known issue with the replicator and should only affect a few pixels. These pixels will be marked as unlabelled."
            )

        return VisionSensor.SEMANTIC_REMAPPER.remap(replicator_mapping, semantic_class_id_to_name(), img, image_keys)

    def _instance_labels_for_scene(self, raw_labels, tables):
        """Share path normalization across scenes and apply local object names in raw ID order."""
        key = "instance_labels"
        if key not in tables:
            base = dict(self._iter_instance_labels(raw_labels.copy(), resolve_objects=False))
            floor = og.sim.floor_plane
            floor_path = floor.prim_path if floor is not None else None
            path_ids = {
                path: int(raw_id)
                for raw_id, path in raw_labels.items()
                if int(raw_id) >= 2 and path != floor_path and path.startswith("/")
            }
            tables[key] = base, path_ids
        base, path_ids = tables[key]
        labels = base.copy()
        for obj in self.scene.objects:
            raw_id = path_ids.get(obj.prim_path)
            if raw_id is not None:
                labels[raw_id] = obj.name
        return labels

    def _iter_instance_labels(self, id_to_labels, id=False, *, resolve_objects=True):
        """Yield normalized instance labels using this camera's scene."""
        # Sometimes 0 and 1 show up in the image, but they are not in the id_to_labels mapping
        id_to_labels.update({"0": "BACKGROUND"})
        if not id:
            id_to_labels.update({"1": "UNLABELLED"})

        for key, value in id_to_labels.items():
            key = int(key)
            if value in ["BACKGROUND", "UNLABELLED"]:
                value = value.lower()
            elif "/" in value:
                # Instance Segmentation
                if not id:
                    # Case 1: This is the ground plane
                    if og.sim.floor_plane is not None and value == og.sim.floor_plane.prim_path:
                        value = "groundPlane"
                    else:
                        # Case 2: Check if this is an object, e.g. '/World/scene_0/breakfast_table', '/World/scene_0/dishtowel'
                        obj = None
                        if resolve_objects:
                            if self.scene is not None:
                                # If this is a camera within a scene, we check the object registry of the scene
                                obj = self.scene.object_registry("prim_path", value)
                            else:
                                # If this is the viewer camera, we check each object registry
                                for scene in og.sim.scenes:
                                    obj = scene.object_registry("prim_path", value)
                                    if obj:
                                        break
                        if obj is not None:
                            # This is an object, so we remap the instance segmentation label to the object name
                            value = obj.name
                        # Case 3: Check if this is a particle system
                        else:
                            # This is a particle system
                            path_split = value.split("/")
                            prim_name = path_split[-1]
                            system_matched = False
                            # Case 3.1: Filter out macro particle systems
                            # e.g. '/World/scene_0/diced__apple/particles/diced__appleParticle0', '/World/scene_0/breakfast_table/base_link/stainParticle0'
                            if "Particle" in prim_name:
                                macro_system_name = prim_name.split("Particle")[0]
                                if macro_system_name in get_all_system_names():
                                    system_matched = True
                                    value = macro_system_name
                            # Case 3.2: Filter out micro particle systems
                            # e.g. '/World/scene_0/water/waterInstancer0/prototype0_1', '/World/scene_0/white_rice/white_riceInstancer0/prototype0'
                            else:
                                # If anything in path_split has "Instancer" in it, we know it's a micro particle system
                                for path in path_split:
                                    if "Instancer" in path:
                                        # This is a micro particle system
                                        system_matched = True
                                        value = path.split("Instancer")[0]
                                        break
                            # Case 4: If nothing matched, we label it as unlabelled
                            if not system_matched:
                                value = "unlabelled"
                # Instance ID Segmentation
                else:
                    # The only thing we do here is for micro particle system, we clean its name
                    # e.g. a raw path looks like '/World/scene_0/water/waterInstancer0/prototype0.proto0_prototype0_id0'
                    # we clean it to '/World/scene_0/water/waterInstancer0/prototype0'
                    # Case 1: This is a micro particle system
                    # e.g. '/World/scene_0/water/waterInstancer0/prototype0.proto0_prototype0_id0', '/World/scene_0/white_rice/white_riceInstancer0/prototype0.proto0_prototype0_id0'
                    if "Instancer" in value and "." in value:
                        # This is a micro particle system
                        value = value[: value.rfind(".")]
                    # Case 2: For everything else, we keep the name as is
                    """
                    e.g.
                    {
                        '54': '/World/scene_0/water/waterInstancer0/prototype0.proto0_prototype0_id0',
                        '60': '/World/scene_0/water/waterInstancer0/prototype0.proto0_prototype0_id0',
                        '30': '/World/scene_0/breakfast_table/base_link/stainParticle1',
                        '27': '/World/scene_0/diced__apple/particles/diced__appleParticle0',
                        '58': '/World/scene_0/white_rice/white_riceInstancer0/prototype0.proto0_prototype0_id0',
                        '64': '/World/scene_0/white_rice/white_riceInstancer0/prototype0.proto0_prototype0_id0',
                        '40': '/World/scene_0/diced__apple/particles/diced__appleParticle1',
                        '48': '/World/scene_0/breakfast_table/base_link/stainParticle0',
                        '1': '/World/ground_plane/geom',
                        '19': '/World/scene_0/dishtowel/base_link_cloth',
                        '6': '/World/scene_0/breakfast_table/base_link/visuals'
                    }
                    """
            else:
                # TODO: This is a temporary fix unexpected labels e.g. INVALID introduced in new Isaac Sim versions
                value = "unlabelled"

            yield key, value

    def _remap_instance_segmentation(self, img, id_to_labels, id=False, image_keys=None):
        """Return the remapped instance segmentation image and its visible labels."""
        replicator_mapping = {}
        for key, value in self._iter_instance_labels(id_to_labels, id=id):
            self._register_instance(value, id=id)
            replicator_mapping[key] = value

        # This is a temporary fix for the problem where some small number of pixels show up in the image, but not in the info (id_to_labels).
        # We identify these values and mark them as unlabelled.
        if image_keys is None:
            image_keys = th.unique(img).tolist()
        for key in image_keys:
            if str(key) not in id_to_labels:
                value = "unlabelled"
                self._register_instance(value, id=id)
                replicator_mapping[key] = value

        registry = VisionSensor.INSTANCE_ID_REGISTRY if id else VisionSensor.INSTANCE_REGISTRY
        remapper = VisionSensor.INSTANCE_ID_REMAPPER if id else VisionSensor.INSTANCE_REMAPPER

        if not set(image_keys).issubset(replicator_mapping):
            log.warning(
                "Some instance IDs in the image are not in the id_to_labels mapping. This is a known issue with the replicator and should only affect a few pixels. These pixels will be marked as unlabelled."
            )

        return remapper.remap(replicator_mapping, registry, img, image_keys)

    def _register_instance(self, instance_name, id=False):
        registry = VisionSensor.INSTANCE_ID_REGISTRY if id else VisionSensor.INSTANCE_REGISTRY
        if instance_name not in registry.values():
            registry[len(registry)] = instance_name

    def _remap_bounding_box_semantic_ids(self, bboxes, id_to_labels):
        """
        Remap the semantic IDs of the bounding boxes to our own semantic IDs.

        Args:
            bboxes (list of dict): List of bounding boxes to remap
            id_to_labels (dict): Dictionary of semantic IDs to class labels
        Returns:
            list of dict: Remapped list of bounding boxes
            dict: Remapped id_to_labels dictionary
        """
        replicator_mapping = self._preprocess_semantic_labels(id_to_labels)
        for bbox in bboxes:
            bbox["semanticId"] = semantic_class_name_to_id()[replicator_mapping[bbox["semanticId"]]]
        # Replicator returns each box as a numpy.void; we convert them to tuples here
        bboxes = [box.tolist() for box in bboxes]
        info = {semantic_class_name_to_id()[val]: val for val in replicator_mapping.values()}
        return bboxes, info

    def add_modality(self, modality):
        # Check if we already have this modality (if so, no need to initialize it explicitly)
        should_initialize = modality not in self._modalities

        # Run super
        super().add_modality(modality=modality)

        # We also need to initialize this new modality
        if should_initialize:
            self.initialize_sensors(names=modality)

    def remove_modality(self, modality):
        # Check if we don't have this modality (if not, no need to remove it explicitly)
        should_remove = modality in self._modalities

        # Run super
        super().remove_modality(modality=modality)

        if should_remove:
            self._remove_modality_from_backend(modality=modality)

    def _add_modality_to_backend(self, modality):
        """
        Helper function to add specified modality @modality to the omniverse Replicator backend so that its data is
        generated during get_obs()
        Args:
            modality (str): Name of the modality to add to the Replicator backend
        """
        if not og.sim.render_backend.supports_camera_capture:
            return
        if self._annotators.get(modality, None) is None:
            with og.sim.editing_usd():
                self._annotators[modality] = og.sim.render_backend.create_annotator(self.raw_sensor_types[modality])
                og.sim.render_backend.attach_modality(self._annotators[modality], self._render_product)

    def _remove_modality_from_backend(self, modality):
        """
        Helper function to remove specified modality @modality from the omniverse Replicator backend so that its data is
        no longer generated during get_obs()
        Args:
            modality (str): Name of the modality to remove from the Replicator backend
        """
        if self._annotators.get(modality, None) is not None:
            with og.sim.editing_usd():
                og.sim.render_backend.detach_modality(self._annotators[modality], self._render_product)
            self._annotators[modality] = None

    def remove(self):
        # Remove from global sensors dictionary
        self.SENSORS.pop(self.prim_path, None)

        # Remove all modalities
        for modality in tuple(self.modalities):
            self.remove_modality(modality)

        # Destroy the render product
        if self._render_product is not None:
            with og.sim.editing_usd():
                og.sim.render_backend.destroy_camera_resource(self._render_product)

        # Remove the viewport if it exists.
        if self._viewport is not None:
            # Remove the viewport if it's not the main viewport
            if self._viewport.name != "Viewport":
                with og.sim.editing_usd():
                    self._viewport.destroy()
            else:
                # We're deleting our camera, so set the normal viewport camera to the default /Perspective camera
                self.active_camera_path = "/OmniverseKit_Persp"

        # Run super
        super().remove()

    @property
    def render_product(self):
        """
        Returns:
            HydraTexture: Render product associated with this viewport and camera
        """
        return self._render_product

    @property
    def camera_parameters(self):
        """
        Returns a dictionary of keyword-mapped relevant intrinsic and extrinsic camera parameters for this vision sensor.
        The returned dictionary includes the following keys and their corresponding data types:

        - "cameraAperture": th.tensor (float32) - Camera aperture dimensions.
        - "cameraApertureOffset": th.tensor (float32) - Offset of the camera aperture.
        - "cameraFisheyeLensP": th.tensor (float32) - Fisheye lens P parameter.
        - "cameraFisheyeLensS": th.tensor (float32) - Fisheye lens S parameter.
        - "cameraFisheyeMaxFOV": float - Maximum field of view for fisheye lens.
        - "cameraFisheyeNominalHeight": int - Nominal height for fisheye lens.
        - "cameraFisheyeNominalWidth": int - Nominal width for fisheye lens.
        - "cameraFisheyeOpticalCentre": th.tensor (float32) - Optical center for fisheye lens.
        - "cameraFisheyePolynomial": th.tensor (float32) - Polynomial parameters for fisheye lens distortion.
        - "cameraFocalLength": float - Focal length of the camera.
        - "cameraFocusDistance": float - Focus distance of the camera.
        - "cameraFStop": float - F-stop value of the camera.
        - "cameraModel": str - Camera model identifier.
        - "cameraNearFar": th.tensor (float32) - Near and far plane distances.
        - "cameraProjection": th.tensor (float32) - Camera projection matrix.
        - "cameraViewTransform": th.tensor (float32) - Camera view transformation matrix.
        - "metersPerSceneUnit": float - Scale factor from scene units to meters.
        - "renderProductResolution": th.tensor (int32) - Resolution of the rendered product.

        Returns:
            dict: Keyword-mapped relevant intrinsic and extrinsic camera parameters for this vision sensor.
        """
        # Add the camera params modality if it doesn't already exist
        if "camera_params" not in self._annotators:
            self.initialize_sensors(names="camera_params")
            # Requires 4 render updates for camera params annotator to become active
            for _ in range(4):
                og.sim.render()
        # Grab and return the parameters
        return og.sim.render_backend.get_modality_data(self._annotators["camera_params"])

    @property
    def viewer_visibility(self):
        """
        Returns:
            bool: Whether the viewer is visible or not
        """
        return False if self._viewport is None else self._viewport.visible

    @viewer_visibility.setter
    def viewer_visibility(self, visible):
        """
        Sets whether the viewer should be visible or not in the Omni UI

        Args:
            visible (bool): Whether the viewer should be visible or not
        """
        if self._viewport is None:
            return
        self._viewport.visible = visible
        # Requires 1 render update to propagate changes
        og.sim.render()

    @property
    def image_height(self):
        """
        Returns:
            int: Image height of this sensor, in pixels
        """
        return self._image_height if self._viewport is None else self._viewport.viewport_api.get_texture_resolution()[1]

    @image_height.setter
    def image_height(self, height):
        """
        Sets the image height @height for this sensor

        Args:
            height (int): Image height of this sensor, in pixels
        """
        self._image_height = height
        width = self._image_width
        if self._viewport is not None:
            width, _ = self._viewport.viewport_api.get_texture_resolution()
            self._viewport.viewport_api.set_texture_resolution((width, height))

        self._recreate_render_product(width, height)

    @property
    def image_width(self):
        """
        Returns:
            int: Image width of this sensor, in pixels
        """
        return self._image_width if self._viewport is None else self._viewport.viewport_api.get_texture_resolution()[0]

    @image_width.setter
    def image_width(self, width):
        """
        Sets the image width @width for this sensor

        Args:
            width (int): Image width of this sensor, in pixels
        """
        self._image_width = width
        height = self._image_height
        if self._viewport is not None:
            _, height = self._viewport.viewport_api.get_texture_resolution()
            self._viewport.viewport_api.set_texture_resolution((width, height))

        self._recreate_render_product(width, height)

    @property
    def clipping_range(self):
        """
        Returns:
            2-tuple: [min, max] value of the sensor's clipping range, in meters
        """
        return th.tensor(self.get_attribute("clippingRange"))

    @clipping_range.setter
    def clipping_range(self, limits):
        """
        Sets the clipping range @limits for this sensor

        Args:
            limits (2-tuple): [min, max] value of the sensor's clipping range, in meters
        """
        self.set_attribute(attr="clippingRange", val=lazy.pxr.Gf.Vec2f(*limits))
        # In order for sensor changes to propagate, we must toggle its visibility
        self.visible = False
        # A single update step has to happen here before we toggle visibility for changes to propagate
        og.sim.render()
        self.visible = True

    @property
    def horizontal_aperture(self):
        """
        Returns:
            float: horizontal aperture of this sensor, in mm
        """
        return self.get_attribute("horizontalAperture")

    @horizontal_aperture.setter
    def horizontal_aperture(self, length):
        """
        Sets the focal length @length for this sensor

        Args:
            length (float): horizontal aperture of this sensor, in meters
        """
        self.set_attribute("horizontalAperture", length)

    @property
    def focal_length(self):
        """
        Returns:
            float: focal length of this sensor, in mm
        """
        return self.get_attribute("focalLength")

    @focal_length.setter
    def focal_length(self, length):
        """
        Sets the focal length @length for this sensor

        Args:
            length (float): focal length of this sensor, in mm
        """
        self.set_attribute("focalLength", length)

    @property
    def focus_distance(self):
        """
        Returns:
            float: focus distance of this sensor, in mm
        """
        return self.get_attribute("focusDistance")

    @focus_distance.setter
    def focus_distance(self, distance):
        """
        Sets the focus distance @distance for this sensor

        Args:
            distance (float): focus distance of this sensor, in mm
        """
        self.set_attribute("focusDistance", distance)

    @property
    def fstop(self):
        """
        Returns:
            float: fstop of this sensor
        """
        return self.get_attribute("fStop")

    @fstop.setter
    def fstop(self, val):
        """
        Sets the fstop for this sensor

        Args:
            val (float): fstop of this sensor
        """
        self.set_attribute("fStop", val)

    @property
    def active_camera_path(self):
        """
        Returns:
            str: prim path of the active camera attached to this vision sensor
        """
        return None if self._viewport is None else self._viewport.viewport_api.get_active_camera().pathString

    @active_camera_path.setter
    def active_camera_path(self, path):
        """
        Sets the active camera prim path @path for this vision sensor. Note: Must be a valid Camera prim path

        Args:
            path (str): Prim path to the camera that will be attached to this vision sensor
        """
        if self._viewport is None:
            raise RuntimeError(
                "Cannot set active_camera_path because this sensor has no viewport. "
                "Set gm.HEADLESS=False to enable viewport textures."
            )
        self._viewport.viewport_api.set_active_camera(path)
        # Requires 6 updates to propagate changes
        for i in range(6):
            og.sim.render()

    @property
    def intrinsic_matrix(self):
        """
        Returns:
            n-array: (3, 3) camera intrinsic matrix. Transforming point p (x,y,z) in the camera frame via K * p will
                produce p' (x', y', w) - the point in the image plane. To get pixel coordiantes, divide x' and y' by w
        """
        P = self.camera_parameters["cameraProjection"].reshape(4, 4)
        width, height = self.camera_parameters["renderProductResolution"]
        fx = P[0, 0] * width / 2.0
        fy = P[1, 1] * height / 2.0
        cx = (1.0 - P[0, 2]) * width / 2.0
        cy = (1.0 - P[1, 2]) * height / 2.0
        K = th.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        # Explicitly sanity check for null values here
        degen_mat = th.zeros(3, 3)
        degen_mat[2, 2] = 1.0
        assert not th.all(K == degen_mat).item(), f"intrinsic matrix for sensor: {self.name} is degenerate!"

        return K

    @property
    def _obs_space_mapping(self):
        # Generate the complex space types for special modalities:
        # {"bbox_2d_tight", "bbox_2d_loose", "bbox_3d"}
        bbox_3d_space = gym.spaces.Sequence(
            space=gym.spaces.Tuple(
                (
                    gym.spaces.Box(low=0, high=MAX_CLASS_COUNT, shape=(), dtype=NumpyTypes.UINT32),  # semanticId
                    gym.spaces.Box(low=-float("inf"), high=float("inf"), shape=(), dtype=NumpyTypes.FLOAT32),  # x_min
                    gym.spaces.Box(low=-float("inf"), high=float("inf"), shape=(), dtype=NumpyTypes.FLOAT32),  # y_min
                    gym.spaces.Box(low=-float("inf"), high=float("inf"), shape=(), dtype=NumpyTypes.FLOAT32),  # z_min
                    gym.spaces.Box(low=-float("inf"), high=float("inf"), shape=(), dtype=NumpyTypes.FLOAT32),  # x_max
                    gym.spaces.Box(low=-float("inf"), high=float("inf"), shape=(), dtype=NumpyTypes.FLOAT32),  # y_max
                    gym.spaces.Box(low=-float("inf"), high=float("inf"), shape=(), dtype=NumpyTypes.FLOAT32),  # z_max
                    gym.spaces.Box(
                        low=-float("inf"), high=float("inf"), shape=(4, 4), dtype=NumpyTypes.FLOAT32
                    ),  # transform
                    gym.spaces.Box(low=-1.0, high=1.0, shape=(), dtype=NumpyTypes.FLOAT32),  # occlusion ratio
                )
            )
        )

        bbox_2d_space = gym.spaces.Sequence(
            space=gym.spaces.Tuple(
                (
                    gym.spaces.Box(low=0, high=MAX_CLASS_COUNT, shape=(), dtype=NumpyTypes.UINT32),  # semanticId
                    gym.spaces.Box(low=0, high=MAX_VIEWER_SIZE, shape=(), dtype=NumpyTypes.INT32),  # x_min
                    gym.spaces.Box(low=0, high=MAX_VIEWER_SIZE, shape=(), dtype=NumpyTypes.INT32),  # y_min
                    gym.spaces.Box(low=0, high=MAX_VIEWER_SIZE, shape=(), dtype=NumpyTypes.INT32),  # x_max
                    gym.spaces.Box(low=0, high=MAX_VIEWER_SIZE, shape=(), dtype=NumpyTypes.INT32),  # y_max
                    gym.spaces.Box(low=-1.0, high=1.0, shape=(), dtype=NumpyTypes.FLOAT32),  # occlusion ratio
                )
            )
        )

        obs_space_mapping = dict(
            rgb=((self.image_height, self.image_width, 4), 0, 255, NumpyTypes.UINT8),
            depth=((self.image_height, self.image_width), 0.0, float("inf"), NumpyTypes.FLOAT32),
            depth_linear=((self.image_height, self.image_width), 0.0, float("inf"), NumpyTypes.FLOAT32),
            normal=((self.image_height, self.image_width, 4), -1.0, 1.0, NumpyTypes.FLOAT32),
            seg_semantic=((self.image_height, self.image_width), 0, MAX_CLASS_COUNT, NumpyTypes.UINT32),
            seg_instance=((self.image_height, self.image_width), 0, MAX_INSTANCE_COUNT, NumpyTypes.UINT32),
            seg_instance_id=((self.image_height, self.image_width), 0, MAX_INSTANCE_COUNT, NumpyTypes.UINT32),
            flow=((self.image_height, self.image_width, 4), -float("inf"), float("inf"), NumpyTypes.FLOAT32),
            bbox_2d_tight=bbox_2d_space,
            bbox_2d_loose=bbox_2d_space,
            bbox_3d=bbox_3d_space,
            pointcloud=((self.image_height * self.image_width, 6), -float("inf"), float("inf"), NumpyTypes.FLOAT32),
        )

        return obs_space_mapping

    @classmethod
    def clear(cls):
        """
        Clear all the class-wide variables.
        """
        # Remove all sensors
        for sensor in tuple(cls.SENSORS.values()):
            sensor.remove()

        # Render to update
        og.sim.render()

        cls.SEMANTIC_REMAPPER = Remapper()
        cls.INSTANCE_REMAPPER = Remapper()
        cls.INSTANCE_ID_REMAPPER = Remapper()
        cls.SENSORS = dict()
        cls.KNOWN_SEMANTIC_IDS = set()
        cls.KEY_ARRAY = None
        cls.INSTANCE_REGISTRY = {0: "background", 1: "unlabelled"}
        cls.INSTANCE_ID_REGISTRY = {0: "background"}

    @classproperty
    def all_modalities(cls):
        return {modality for modality in cls.ALL_MODALITIES if modality != "camera_params"}

    @classproperty
    def raw_sensor_types(cls):
        return cls.RAW_SENSOR_TYPES.copy()

    @classproperty
    def no_noise_modalities(cls):
        # bounding boxes and camera state should not have noise
        return {"bbox_2d_tight", "bbox_2d_loose", "bbox_3d"}
