import hashlib
import os
import tempfile
from abc import ABCMeta
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Literal, cast

import torch as th
from omnigibson.utils.bddl_utils import get_knowledge_base

from og_newton_runtime.layers import LayerStamps, attach_reference, composition_inputs, export_reference, layer_stamp
import omnigibson as og
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.macros import create_module_macros, gm
from omnigibson.object_states import Saturated
from omnigibson.object_states.factory import (
    get_default_states,
    get_fire_states,
    get_requirements_for_ability,
    get_state_name,
    get_states_and_params_for_ability,
    get_states_by_dependency_order,
    get_steam_states,
    get_texture_change_priority,
    get_texture_change_states,
    get_visual_states,
)
from omnigibson.object_states.heat_source_or_sink import HeatSourceOrSink
from omnigibson.object_states.object_state_base import REGISTERED_OBJECT_STATES
from omnigibson.object_states.on_fire import OnFire
from omnigibson.usd.geometry import set_mesh_physics_material
from omnigibson.usd.stage import set_prim_attribute, set_prim_visibility
from omnigibson.usd.transform import AuthoredFrame, import_frame
from omnigibson.entities.dynamic import DynamicBodyAPI
from omnigibson.utils.asset_utils import decrypt_file, get_usd_source_path
from omnigibson.utils.constants import EmitterType, PrimType
from omnigibson.utils.python_utils import Registerable, classproperty, extract_class_init_kwargs_from_dict, get_uuid
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    PhysicsMaterial,
    absolute_prim_path_to_scene_relative,
    add_asset_to_stage,
    compute_kinematic_only,
    create_joint,
)
from omnigibson.utils.vision_utils import add_semantic_label

# Base classes are fixed when importing OmniGibson. Check the actual
# backend on load, after the application has configured its macros.
from omnigibson.usd import NATIVE_ASSETS as _NATIVE_ASSETS, get_asset_importer


if TYPE_CHECKING:
    from pxr import Usd

    from og_newton_runtime.assets import AssetLayout
    from og_newton_runtime.exports import LayerJob

if TYPE_CHECKING or _NATIVE_ASSETS:
    from omnigibson.objects.newton_entity import NewtonEntity as _EntityBase
else:
    from omnigibson.usd.legacy import EntityPrim as _EntityBase


# Global dicts that will contain mappings
REGISTERED_OBJECTS = dict()

# Create module logger
log = create_module_logger(module_name=__name__)

# Create settings for this module
m = create_module_macros(module_path=__file__)

# Settings for highlighting objects
m.HIGHLIGHT_RGB = [1.0, 0.1, 0.92]  # Default highlighting (R,G,B) color when highlighting objects
m.HIGHLIGHT_INTENSITY = 10000.0  # Highlight intensity to apply, range [0, 10000)

# Physics settings for objects -- see https://nvidia-omniverse.github.io/PhysX/physx/5.3.1/docs/RigidBodyDynamics.html?highlight=velocity%20iteration#solver-iterations
m.DEFAULT_SOLVER_POSITION_ITERATIONS = 32
m.DEFAULT_SOLVER_VELOCITY_ITERATIONS = 1

m.STEAM_EMITTER_SIZE_RATIO = [0.8, 0.8, 0.4]  # (x,y,z) scale of generated steam relative to its object, range [0, inf)
m.STEAM_EMITTER_DENSITY_CELL_RATIO = 0.1  # scale of steam density relative to its object, range [0, inf)
m.STEAM_EMITTER_HEIGHT_RATIO = 0.6  # z-height of generated steam relative to its object's native height, range [0, inf)
m.FIRE_EMITTER_HEIGHT_RATIO = 0.4  # z-height of generated fire relative to its object's native height, range [0, inf)


# Counter that assigns each flow emitter a unique layer number so emitters don't interfere.
_EMITTER_LAYER_COUNTER = 1


@dataclass(frozen=True, slots=True)
class _PreparedUSD:
    """Private reference and configuration resolved from one source revision."""

    path: str
    source_hash: str
    layers: LayerStamps
    reuse_after_prebuild: bool
    scale: th.Tensor | None
    kinematic_only: bool
    articulated_prefix: bool
    articulated: bool | None


# Multiple instances can reference the same private USD. Always compare the
# digest from the current load, even if size and modification time match.
_PREPARED_USDS: dict[tuple, _PreparedUSD] = {}


def _prepared_reference(obj, key, digest, exports):
    entry = exports.pending_references.get(key) if exports is not None else None
    if entry is None:
        entry = _PREPARED_USDS.get(key)
    prebuilt = vars(obj).pop("_prebuilt_asset", None)
    if entry is None and prebuilt is not None:
        # Prebuild may have resolved kinematic_only and the articulated prefix.
        # Only this object can consume the original key, once, after revalidation.
        resolved, path, original = prebuilt
        if key == resolved and obj._relative_prim_path == path and obj._can_reuse_prebuild():
            entry = _PREPARED_USDS.get(original)
    if entry is None or entry.source_hash != digest:
        return None
    if not obj._encrypted and layer_stamp(obj._usd_path) is None:
        return None
    if any(layer_stamp(path) != stamp for path, stamp in entry.layers):
        return None
    return entry


@dataclass(frozen=True, slots=True)
class _LayerInput:
    """An opened stage or a verified worker preview, with its composition dependencies."""

    stage: "Usd.Stage | None" = None
    directory: str | None = None
    preview: "tuple[AssetLayout, LayerJob] | None" = None
    dependencies: LayerStamps | None = ()


def _open_private_layer(obj, usd_path, directory, exports):
    """Keep path-based hooks on their saved input and delegate only pristine datasets."""
    from og_newton_runtime.layers import can_reuse_binary_layer, resolve_asset_paths

    backend = og.require_simulator().physics_backend
    standard = (
        _NATIVE_ASSETS
        and getattr(obj._preapply_articulation_root, "__func__", None) is USDObject._preapply_articulation_root
    )
    equivalent = getattr(backend, "physics_equivalent", False)
    eligible = (
        exports
        and standard
        and obj._can_reuse_prebuild()
        and get_asset_importer() is not None
        and obj.prim_type == PrimType.RIGID
    )
    # Deriving a scale from ig:nativeBB requires the live default prim.
    needs_bounds = obj._load_config.get("bounding_box") is not None and obj._load_config.get("scale") is None
    if eligible and equivalent and not needs_bounds:
        preview = exports.take_layout(usd_path, directory)
        if preview is not None:
            return _LayerInput(directory=directory, preview=preview)

    stage = lazy.pxr.Usd.Stage.Open(usd_path)
    if eligible and not stage.GetRootLayer().dirty and can_reuse_binary_layer(stage):
        return _LayerInput(stage, directory)

    resolve_asset_paths(stage, directory)
    reuse = standard and can_reuse_binary_layer(stage)
    if not (reuse and equivalent and obj._can_reuse_prebuild()):
        stage.Save()
        if not reuse or stage.GetRootLayer().dirty:
            return _LayerInput(dependencies=composition_inputs(stage))
    return _LayerInput(stage)


def _as_key(value):
    """Hashable, exact form of a load config value (None, bool, number, list or tensor)"""
    if value is None or isinstance(value, (bool, str)):
        return value
    # Python float equality merges signed zeros and flattening discards the input shape.
    array = th.as_tensor(value).detach().cpu().double().numpy()
    return array.shape, array.tobytes()


def _resolve_kinematic_mode(obj, default_prim, n_joints, n_fixed_joints, has_attachment):
    """Resolve the effective scale before deciding whether to author a fixed joint."""
    scale = obj._get_preapply_scale(default_prim)
    # A missing scale lets a primitive derive its size from radius or height.
    if obj._load_config.get("scale") is not None or not th.allclose(scale, th.ones_like(scale)):
        obj._load_config["scale"] = scale

    kinematic_only = compute_kinematic_only(
        obj.fixed_base,
        scale,
        n_joints,
        n_fixed_joints,
        obj._load_config.get("kinematic_only"),
        has_attachment,
    )
    obj._load_config["kinematic_only"] = kinematic_only
    return kinematic_only


def _open_source_stage(obj, usd_path):
    # Custom hooks may depend on the exact identifier of the source layer.
    if (
        _NATIVE_ASSETS
        and usd_path.endswith(".usda")
        and getattr(obj._apply_usd_hotfixes, "__func__", None) is USDObject._apply_usd_hotfixes
        and getattr(obj._get_preapply_scale, "__func__", None) is USDObject._get_preapply_scale
        and obj._source_topology is USDObject._source_topology
    ):
        from og_newton_runtime.layers import open_stage

        return open_stage(usd_path)
    return lazy.pxr.Usd.Stage.Open(usd_path)


class USDObject(_EntityBase, Registerable, metaclass=ABCMeta):
    """
    USDObject is the interface that all OmniGibson objects must implement.
    Objects are instantiated from a USD file and can be composed of one or more links and joints.
    """

    def __init__(
        self,
        name,
        usd_path,
        encrypted=False,
        relative_prim_path=None,
        category="object",
        scale=None,
        visible=True,
        fixed_base=False,
        visual_only=False,
        kinematic_only=None,
        self_collisions=False,
        prim_type=PrimType.RIGID,
        link_physics_materials=None,
        load_config=None,
        abilities=None,
        include_default_states=True,
        recorded_non_kin_state_names=None,
        expected_file_hash=None,
        **kwargs,
    ):
        """
        Args:
            name (str): Name for the object. Names need to be unique per scene
            usd_path (str): global path to the USD file to load
            encrypted (bool): whether this file is encrypted (and should therefore be decrypted) or not
            relative_prim_path (None or str): The path relative to its scene prim for this object. If not specified, it defaults to /<name>.
            category (str): Category for the object. Defaults to "object".
            scale (None or float or 3-array): if specified, sets either the uniform (float) or x,y,z (3-array) scale
                for this object. A single number corresponds to uniform scaling along the x,y,z axes, whereas a
                3-array specifies per-axis scaling.
            visible (bool): whether to render this object or not in the stage
            fixed_base (bool): whether to fix the base of this object or not
            visual_only (bool): Whether this object should be visual only (and not collide with any other objects)
            kinematic_only (None or bool): Whether this object should be kinematic only (and not get affected by any
                collisions). If None, then this value will be set to True if @fixed_base is True and some other criteria
                are satisfied (see usd_object.py post_load function), else False.
            self_collisions (bool): Whether to enable self collisions for this object
            prim_type (PrimType): Which type of prim the object is, Valid options are: {PrimType.RIGID, PrimType.CLOTH}
            link_physics_materials (None or dict): Maps link names to collision material parameters.
                Each entry can specify "static_friction", "dynamic_friction", and "restitution".
            load_config (None or dict): If specified, should contain keyword-mapped values that are relevant for
                loading this prim at runtime.
            abilities (None or dict): If specified, manually adds specific object states to this object. It should be
                a dict in the form of {ability: {param: value}} containing object abilities and parameters to pass to
                the object state instance constructor.
            include_default_states (bool): whether to include the default object states from @get_default_states
            recorded_non_kin_state_names (None or list[str]): Non-kinematic state classes present in a recording
                that this object is being constructed to replay. Missing current states are constructed before
                initialization so serialized rows from an older taxonomy retain their recorded layout. None for
                ordinary, non-playback construction.
            expected_file_hash (str): The expected hash of the file to load. This is used to check if the file has changed. None to disable check.
            kwargs (dict): Additional keyword arguments that are used for other super() calls from subclasses, allowing
                for flexible compositions of various object subclasses (e.g.: Robot is USDObject).
                Note that this base object does NOT pass kwargs down into the Prim-type super() classes, and we assume
                that kwargs are only shared between all SUBclasses (children), not SUPERclasses (parents).
        """
        self._usd_path = usd_path
        self._encrypted = encrypted
        self._expected_file_hash = expected_file_hash
        # Generate default prim path if none is specified
        relative_prim_path = f"/{name}" if relative_prim_path is None else relative_prim_path

        # Store values
        self._uuid = get_uuid(name, deterministic=True)
        self.category = category
        self.fixed_base = fixed_base
        self._link_physics_materials = dict() if link_physics_materials is None else link_physics_materials

        # Values to be created at runtime
        self._highlighted = False
        self._highlight_color = m.HIGHLIGHT_RGB
        self._highlight_intensity = m.HIGHLIGHT_INTENSITY

        # Object state values
        self._states = None
        self._emitters = dict()
        self._visual_states = None
        self._current_texture_state = None
        self._include_default_states = include_default_states
        self._recorded_non_kin_state_build_order = (
            None if recorded_non_kin_state_names is None else tuple(recorded_non_kin_state_names)
        )
        self._recorded_non_kin_state_names = (
            None if self._recorded_non_kin_state_build_order is None else set(self._recorded_non_kin_state_build_order)
        )
        # Set to the exact per-demo order by the playback wrapper after reset. The constructor
        # receives a union because one environment can replay multiple recordings.
        self._recorded_non_kin_state_order = None

        # Load abilities from taxonomy if needed & possible
        # TODO: Move this to dataset object? Loads B1K abilities for non-B1K objects.
        if abilities is None:
            abilities = {}
            kb_category = get_knowledge_base().get_category(category)
            if kb_category is not None and kb_category.synset is not None:
                abilities = kb_category.synset.abilities
        assert isinstance(abilities, dict), "Object abilities must be in dictionary form."
        self._abilities = abilities

        # Create load config from inputs
        load_config = dict() if load_config is None else load_config
        load_config["scale"] = (
            scale
            if isinstance(scale, th.Tensor)
            else th.tensor(scale, dtype=th.float32)
            if isinstance(scale, Iterable)
            else scale
        )
        load_config["visible"] = visible
        load_config["visual_only"] = visual_only
        load_config["kinematic_only"] = kinematic_only
        load_config["self_collisions"] = self_collisions
        load_config["prim_type"] = prim_type

        # Run super init
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            load_config=load_config,
        )

        # TODO: Super hacky, think of a better way to preserve this info
        # Update init info for this
        self._init_info["args"]["name"] = self.name

    def _prepare_to_load(self, *, exports=None):
        """Prepare to load the USD by decrypting, correcting paths, checking hashes, and
        pre-applying ArticulationRootAPI at the correct location."""
        usd_path = self._usd_path

        source_path = get_usd_source_path(usd_path, encrypted=self._encrypted)
        source_hash = self.check_hash(source_path)

        key = self._prepare_to_load_cache_key(source_path)
        cached = _prepared_reference(self, key, source_hash, exports)
        if cached is not None:
            self._native_articulation = cached.articulated
            if cached.scale is not None:
                self._load_config["scale"] = cached.scale.clone()
            self._load_config["kinematic_only"] = cached.kinematic_only
            if cached.articulated_prefix:
                self._relative_prim_path = f"/articulated__{self.name}"
            return cached.path

        relative_prim_path = self._relative_prim_path
        layer = _LayerInput(dependencies=None)
        if self._encrypted:
            basename = os.path.basename(usd_path)
            tempdir_path = tempfile.mkdtemp(basename, dir=og.tempdir)
            usd_path = os.path.join(tempdir_path, f"{basename}.usd")
            decrypt_file(source_path, usd_path)
            layer = _open_private_layer(self, usd_path, os.path.dirname(source_path), exports)
        elif getattr(self._preapply_articulation_root, "__func__", None) is USDObject._preapply_articulation_root:
            stage = _open_source_stage(self, usd_path)
            if stage is not None:
                layer = _LayerInput(stage, dependencies=composition_inputs(stage))

        prepared = layer.stage is not None or layer.preview is not None
        if prepared:
            usd_path = self._preapply_articulation_root(usd_path, layer=layer, exports=exports)
        else:
            usd_path = self._preapply_articulation_root(usd_path)

        if layer.dependencies is None:
            return usd_path
        if exports is not None and usd_path in exports:
            cache = exports.pending_references
            inputs = layer.dependencies
        else:
            cache = _PREPARED_USDS
            revision = layer_stamp(usd_path)
            if revision is None:
                return usd_path
            inputs = ((usd_path, revision), *layer.dependencies)
        scale = self._load_config.get("scale")
        cache[key] = _PreparedUSD(
            path=usd_path,
            source_hash=source_hash,
            layers=inputs,
            reuse_after_prebuild=self._encrypted and prepared,
            scale=scale.clone() if isinstance(scale, th.Tensor) else None,
            kinematic_only=self._load_config["kinematic_only"],
            articulated=getattr(self, "_native_articulation", None),
            articulated_prefix=self._relative_prim_path != relative_prim_path,
        )
        return usd_path

    def _prepare_to_load_cache_key(self, source_path):
        """
        Everything the result of _prepare_to_load depends on. Subclasses whose _apply_usd_hotfixes or
        _get_preapply_scale read other attributes must add them here.

        Args:
            source_path (str): The asset file that is loaded (the encrypted file if @self._encrypted).

        Returns:
            tuple: Hashable key
        """
        sim = og.require_simulator()
        stat = os.stat(source_path)
        return (
            type(self),
            source_path,
            stat.st_mtime_ns,
            stat.st_size,
            self._encrypted,
            self.fixed_base,
            _as_key(self._load_config.get("scale", None)),
            _as_key(self._load_config.get("kinematic_only", None)),
            bool(self._load_config.get("self_collisions", False)),
            self._relative_prim_path.startswith("/controllable"),
            self._relative_prim_path.startswith("/articulated__"),
            type(sim.physics_backend),
            get_asset_importer() is not None,
            str(sim.device),
        )

    def _get_preapply_scale(self, default_prim):
        """
        Returns the scale tensor to use when computing kinematic_only inside _preapply_articulation_root.
        Subclasses can override to derive scale from USD-side data (e.g. ig:nativeBB for dataset objects).

        Args:
            default_prim (Usd.Prim): The default prim of the side stage opened by _preapply_articulation_root.

        Returns:
            th.Tensor: 3-element float scale tensor.
        """
        raw_scale = self._load_config.get("scale", None)
        if raw_scale is not None:
            scale = (
                raw_scale
                if isinstance(raw_scale, th.Tensor)
                else th.tensor(raw_scale, dtype=th.float32, device=og.sim.device)
            )
            if scale.dim() == 0:
                scale = scale.expand(3)
            return scale.float().to(og.sim.device)
        return th.ones(3, device=og.sim.device)

    def _apply_usd_hotfixes(self, stage, default_prim):
        """
        Hook for patching the object's USD in place before anything else inspects it. Subclasses can override to
        fix up asset-side annotation bugs that we cannot currently re-export the assets for.

        Args:
            stage (Usd.Stage): The side stage opened by _preapply_articulation_root.
            default_prim (Usd.Prim): The default prim of @stage.
        """
        pass

    @staticmethod
    def _source_topology(default_prim):
        from og_newton_runtime.assets import read_topology

        # Source joints can acquire their endpoints later, during scene composition.
        topology = read_topology(default_prim, source=True)
        return topology.movable, topology.fixed, topology.has_attachment, default_prim.GetChild(topology.root)

    def _preapply_articulation_root(self, usd_path, *, layer=None, exports=None):
        """
        Opens @usd_path if necessary, strips any existing ArticulationRootAPI, determines the correct prim to
        carry it, applies it there, and returns a path to the modified USD written to a temp file.
        """
        sim = og.require_simulator()
        if layer is None:
            layer = _LayerInput(_open_source_stage(self, usd_path))
        stage = layer.stage
        layout, prepared = layer.preview or (None, None)
        default_prim = root_link = None
        if layout is None:
            if stage is None:
                raise ValueError(f"Could not open USD asset {usd_path}")
            default_prim = stage.GetDefaultPrim()
            self._apply_usd_hotfixes(stage, default_prim)
            if layer.directory is None:
                for p in cast(Iterable, stage.Traverse()):
                    p.RemoveAPI(lazy.pxr.UsdPhysics.ArticulationRootAPI)
                    sim.physics_backend.strip_articulation_schemas(p)

        native = get_asset_importer() is not None and self.prim_type == PrimType.RIGID
        if native:
            from og_newton_runtime.assets import read_layout

            if layout is None:
                layout = read_layout(default_prim)
            n_joints, n_fixed_joints, has_attachment = layout.movable, layout.fixed, layout.has_attachment
        else:
            n_joints, n_fixed_joints, has_attachment, root_link = self._source_topology(default_prim)

        kinematic_only = _resolve_kinematic_mode(self, default_prim, n_joints, n_fixed_joints, has_attachment)
        if self.fixed_base and not kinematic_only:
            if not native:
                if not default_prim or not root_link:
                    raise ValueError(f"Missing fixed base for {usd_path}")
                create_joint(
                    prim_path=f"{default_prim.GetPath()}/rootJoint",
                    joint_type="FixedJoint",
                    body1=f"{root_link.GetPath()}",
                    stage=stage,
                )
            n_fixed_joints += 1

        articulated = not kinematic_only and n_joints + n_fixed_joints > 0
        if articulated and not self._relative_prim_path.startswith("/controllable"):
            self._relative_prim_path = f"/articulated__{self.name}"
        if native:
            self._native_articulation = articulated
        elif articulated:
            articulation_root_prim = default_prim if self.fixed_base else root_link
            lazy.pxr.UsdPhysics.ArticulationRootAPI.Apply(articulation_root_prim)
            sim.physics_backend.apply_articulation_schemas(
                articulation_root_prim, self_collisions=bool(self._load_config.get("self_collisions", False))
            )

        basename = os.path.basename(usd_path)
        target = os.path.join(tempfile.mkdtemp(basename, dir=og.tempdir), basename)
        # Text layers require a verified binary round trip on the scene thread.
        if exports is not None and not (_NATIVE_ASSETS and target.endswith(".usda")):
            if exports.submit(stage, target, directory=layer.directory, prepared=prepared):
                return target
        return export_reference(stage, target, binary_copy=_NATIVE_ASSETS)

    def _publish_articulation(self, root_link):
        """Mirror the root selected at preparation for public stage queries and edits."""
        sim, root = og.require_simulator(), self.prim
        if not root:
            raise RuntimeError("Articulation publication requires an attached object")
        link = root.GetChild(root_link)
        if not link:
            raise ValueError(f"Missing articulation link {root_link} below {self.prim_path}")
        if self.fixed_base:
            create_joint(
                prim_path=f"{self.prim_path}/rootJoint",
                joint_type="FixedJoint",
                body1=str(link.GetPath()),
                stage=root.GetStage(),
            )
        with sim.editing_usd():
            target = root if self.fixed_base else link
            schema = lazy.pxr.UsdPhysics.ArticulationRootAPI
            if not target.HasAPI(schema):
                schema.Apply(target)
                # The old reference layer appended this role after existing link roles.
                # A strong prepend in the scene would instead put it before the reference.
                token = "PhysicsArticulationRootAPI"
                spec = target.GetStage().GetEditTarget().GetPrimSpecForScenePath(target.GetPath())
                edits = spec.GetInfo("apiSchemas")
                if token in edits.prependedItems and target.GetAppliedSchemas()[-1] != token:
                    edits.prependedItems = [name for name in edits.prependedItems if name != token]
                    edits.appendedItems = [*edits.appendedItems, token]
                    spec.SetInfo("apiSchemas", edits)

    def _can_reuse_prebuild(self) -> bool:
        """Opt in only for in-memory preparation with no path-based hooks or second-pass changes."""
        return False

    def prebuild(self, stage):
        """
        Pre-build this object on an USD stage that is not loaded into Isaac Sim.
        This is useful for pre-compiling scene USDs, speeding up load times especially for parallel envs.
        """
        self._add_prebuilt_reference(stage, self._prepare_reference())

    def _prepare_reference(self, exports=None):
        """Resolve this object's final path and configuration on the scene thread."""
        source = get_usd_source_path(self._usd_path, encrypted=self._encrypted)
        reuse = _NATIVE_ASSETS and self._encrypted and self._can_reuse_prebuild()
        input_key = self._prepare_to_load_cache_key(source) if reuse else None
        usd_path = self._prepare_to_load() if exports is None else self._prepare_to_load(exports=exports)
        pending = exports.pending_references.get(input_key) if exports is not None else None
        return usd_path, input_key, pending

    def _add_prebuilt_reference(self, stage, prepared):
        usd_path, input_key, pending = prepared
        # The /World in the scene USD will be mapped to /World/scene_i in Isaac Sim.
        attach_reference(stage, "/World" + self._relative_prim_path, usd_path)

        if input_key is None:
            return
        if pending is not None:
            revision = layer_stamp(usd_path)
            if revision is None or pending.path != usd_path:
                return
            _PREPARED_USDS[input_key] = replace(pending, layers=((usd_path, revision), *pending.layers))

        entry = _PREPARED_USDS.get(input_key)
        if entry and entry.reuse_after_prebuild and entry.path == usd_path:
            source = get_usd_source_path(self._usd_path, encrypted=self._encrypted)
            self._prebuilt_asset = self._prepare_to_load_cache_key(source), self._relative_prim_path, input_key

    def _load(self):
        return add_asset_to_stage(asset_path=self._prepared_usd_path, prim_path=self.prim_path)

    def load(self, scene):
        # A prebuilt prim still needs its effective scale and kinematic mode before callbacks run.
        self._prepared_usd_path = self._prepare_to_load()
        prim = super().load(scene)
        log.info(f"Loaded {self.name} at {self.prim_path}")
        return prim

    def remove(self):
        # Run super first
        super().remove()

        # Notify user that the object was removed
        log.info(f"Removed {self.name} from {self.prim_path}")

        # Iterate over all states and run their remove call
        for state_instance in self._states.values():
            state_instance.remove()
        for emitter in self._emitters.values():
            if isinstance(emitter["mesh"], AuthoredFrame):
                emitter["mesh"]._detach()
        self._emitters.clear()

    def _post_load(self):
        # Run super first
        super()._post_load()

        # Set visibility
        if "visible" in self._load_config and self._load_config["visible"] is not None:
            self.visible = self._load_config["visible"]

        # Set position / velocity solver iterations if we're not cloth and not kinematic only
        if self._prim_type != PrimType.CLOTH and not self.kinematic_only:
            self.solver_position_iteration_count = m.DEFAULT_SOLVER_POSITION_ITERATIONS
            self.solver_velocity_iteration_count = m.DEFAULT_SOLVER_VELOCITY_ITERATIONS

        if self._link_physics_materials:
            self._bind_link_physics_materials()

        # Add semantics
        add_semantic_label(prim=self.prim, label=self.category)

        # Prepare the object states
        self._states = {}
        self.prepare_object_states()

    def _bind_link_physics_materials(self):
        """Keep runtime material handles separate from the arguments saved for scene restore."""
        material_type = (
            lazy.isaacsim.core.api.materials.physics_material.PhysicsMaterial
            if gm.RENDER_BACKEND == "kit"
            else PhysicsMaterial
        )
        bound_materials = {}
        for link_name, material_info in self._link_physics_materials.items():
            mat_name = f"{link_name}_physics_mat"
            with og.require_simulator().editing_usd():
                physics_mat = material_type(
                    prim_path=f"{self.prim_path}/Looks/{mat_name}",
                    name=mat_name,
                    **material_info,
                )
            for mesh in self._require_links()[link_name].geometry(visual=False):
                set_mesh_physics_material(mesh, physics_mat)
            bound_materials[link_name] = physics_mat
        self._link_physics_materials = bound_materials

    def _initialize(self):
        # Run super first
        super()._initialize()

        # Initialize all states
        for state in self._states.values():
            state.initialize()

        # Check whether this object requires any visual updates
        states_set = set(self.states)
        self._visual_states = states_set & get_visual_states()

        # If we require visual updates, possibly create additional APIs
        if len(self._visual_states) > 0:
            if len(states_set & get_steam_states()) > 0:
                self._create_emitter_apis(EmitterType.STEAM)

            if len(states_set & get_fire_states()) > 0:
                self._create_emitter_apis(EmitterType.FIRE)

    def add_state(self, state):
        """
        Adds state @state with name @name to self.states.

        Args:
            state (ObjectStateBase): Object state instance to add to this object
        """
        assert self._states is not None, "Cannot add state since states have not been initialized yet!"
        assert state.__class__ not in self._states, (
            f"State {state.__class__.__name__} has already been added to this object!"
        )
        self._states[state.__class__] = state

    @property
    def states(self):
        """
        Get the current states of this object.

        Returns:
            dict: Keyword-mapped states for this object
        """
        return self._states

    @property
    def abilities(self):
        """
        Returns:
            dict: Dictionary mapping ability name to ability arguments for this object
        """
        return self._abilities

    @property
    def usd_path(self):
        """
        Returns:
            str: absolute path to this model's USD file
        """
        return self._usd_path

    def check_hash(self, usd_path):
        """
        Check if the hash of the file matches the expected hash.

        Args:
            usd_path (str): The path to the USD file.

        Returns:
            str: The actual digest, even if a saved object expected a different version.
        """
        # Hash the file to record the loaded asset's version
        with open(usd_path, "rb") as f:
            file_hash = None
            if _NATIVE_ASSETS:
                from og_newton_runtime.layers import checked_digest

                file_hash = checked_digest(usd_path, f)
            if file_hash is None:
                hash_md5 = hashlib.md5()
                for chunk in iter(lambda: f.read(65536), b""):
                    hash_md5.update(chunk)
                file_hash = hash_md5.hexdigest()

        # If there is a file hash already in the init info, compare against it to see if the file has changed
        if self._expected_file_hash is not None:
            if file_hash != self._expected_file_hash:
                log.debug(
                    f"Object {self.name} was expected to have USD file hash {self._expected_file_hash} but loaded with {file_hash}. The saved state might be incompatible."
                )
        else:
            # If there is no expected file hash, set the expected file hash to the loaded one
            self._expected_file_hash = file_hash

            # Update the init info too so that the information gets saved with the scene.
            # TODO: Super hacky, think of a better way to preserve this info
            self._init_info["args"]["expected_file_hash"] = file_hash
        return file_hash

    @property
    def is_active(self):
        """
        Returns:
            bool: True if this object is currently considered active -- e.g.: if this object is currently awake
        """
        return not self.kinematic_only and not self.is_asleep or self in self.scene.updated_state_objects

    def state_updated(self):
        """
        Adds this object to this object's scene's updated_state_objects set -- generally called externally
        by owned object state instances when its state is updated. This is useful for tracking when this object
        has had its state updated within the last simulation step
        """
        self.scene.updated_state_objects.add(self)

    def prepare_object_states(self):
        """
        Prepare the state dictionary for an object by generating the appropriate
        object state instances.

        This uses the abilities of the object and the state dependency graph to
        find & instantiate all relevant states.
        """
        states_info = (
            {state_type: {"ability": None, "params": dict()} for state_type in get_default_states()}
            if self._include_default_states
            else dict()
        )

        # Map the state type (class) to ability name and params
        if gm.ENABLE_OBJECT_STATES:
            for ability in tuple(self._abilities.keys()):
                # First, sanity check all ability requirements
                compatible = True
                for requirement in get_requirements_for_ability(ability):
                    compatible, reason = requirement.is_compatible(obj=self)
                    if not compatible:
                        # Print out warning and pop ability
                        log.debug(
                            f"Ability '{ability}' is incompatible with obj {self.name}, "
                            f"because requirement {requirement.__name__} was not met. Reason: {reason}"
                        )
                        self._abilities.pop(ability)
                        break
                if compatible:
                    params = self._abilities[ability]
                    for state_type, state_params in get_states_and_params_for_ability(ability, params):
                        # Fail loudly instead of silently letting the last ability's params win —
                        # a single state instance can't serve two abilities (e.g. an object that
                        # is both a heatSource and flammable is not supported; the BDDL data
                        # generation sanity checks enforce this at the synset level). Raised
                        # unconditionally (not an assert) so python -O cannot skip it.
                        if state_type in states_info:
                            raise ValueError(
                                f"Object {self.name}: state {state_type.__name__} is requested by multiple abilities "
                                f"({states_info[state_type]['ability']} and {ability}); this is not supported."
                            )
                        states_info[state_type] = {
                            "ability": ability,
                            "params": state_type.postprocess_ability_params(state_params, self.scene),
                        }

        # A recording's flattened object state is not self-describing: if the current taxonomy
        # has dropped a state, merely filtering out newly-added current states leaves the reader
        # short and every subsequent object is parsed at the wrong offset. Construct only the
        # missing recorded states here, after current abilities have supplied their parameters
        # but before dependencies and tensor views are initialized. States requiring unavailable
        # parameters or incompatible assets are deliberately allowed to fail loudly below.
        if self._recorded_non_kin_state_build_order is not None:
            for state_name in self._recorded_non_kin_state_build_order:
                if state_name not in REGISTERED_OBJECT_STATES:
                    raise ValueError(f"Object {self.name}: recording references unknown object state {state_name!r}")
                state_type = REGISTERED_OBJECT_STATES[state_name]
                states_info.setdefault(state_type, {"ability": None, "params": dict()})

        # Add the dependencies into the list, too, and sort based on the dependency chain
        # Must iterate over explicit tuple since dictionary changes size mid-iteration
        for state_type in tuple(states_info.keys()):
            # Add each state's dependencies, too. Note that only required dependencies are explicitly added, but both
            # required AND optional dependencies are checked / sorted
            for dependency in state_type.get_dependencies():
                if dependency not in states_info:
                    states_info[dependency] = {"ability": None, "params": dict()}

        # Iterate over all sorted state types, generating the states in topological order.
        self._states = dict()
        for state_type in get_states_by_dependency_order(states=states_info):
            # Skip over any types that are not in our info dict -- these correspond to optional dependencies
            if state_type not in states_info:
                continue

            relevant_params = extract_class_init_kwargs_from_dict(
                cls=state_type, dic=states_info[state_type]["params"], copy=False
            )
            compatible, reason = state_type.is_compatible(obj=self, **relevant_params)
            if compatible:
                self._states[state_type] = state_type(obj=self, **relevant_params)
            else:
                log.debug(f"State {state_type.__name__} is incompatible with obj {self.name}. Reason: {reason}")
                # Remove the ability if it exists
                # Note that the object may still have some of the states related to the desired ability. In this way,
                # we guarantee that the existence of a certain ability in self.abilities means at ALL corresponding
                # object state dependencies are met by the underlying object asset
                ability = states_info[state_type]["ability"]
                if ability in self._abilities:
                    self._abilities.pop(ability)

    def _create_emitter_apis(self, emitter_type):
        """
        Create necessary prims and apis for steam effects.

        Args:
            emitter_type (EmitterType): Emitter to create
        """
        # Specify emitter config.
        emitter_config = {}
        bbox_extent_local = self.native_bbox if hasattr(self, "native_bbox") else self.aabb_extent / self.scale
        if emitter_type == EmitterType.FIRE:
            fire_at_meta_link = True
            if OnFire in self.states:
                # Flammable object: the fire is placed at the companion heat source's link
                # (the heatsource meta link when annotated, e.g. a candle wick; the root link
                # otherwise). OnFire itself is a pure threshold detector and carries no link.
                heat_source = self.states.get(HeatSourceOrSink)
                link = heat_source.link if heat_source is not None else self.root_link
                fire_at_meta_link = link != self.root_link
            elif HeatSourceOrSink in self.states:
                # Only apply fire to non-root-link (i.e.: explicitly specified) heat source links
                # Otherwise, immediately return
                link = self.states[HeatSourceOrSink].link
                if link == self.root_link:
                    return
            else:
                raise ValueError("Unknown fire state")

            emitter_config["name"] = "flowEmitterSphere"
            emitter_config["type"] = "FlowEmitterSphere"
            emitter_config["position"] = (
                (0.0, 0.0, 0.0) if fire_at_meta_link else (0.0, 0.0, bbox_extent_local[2] * m.FIRE_EMITTER_HEIGHT_RATIO)
            )
            emitter_config["fuel"] = 0.6
            emitter_config["coupleRateFuel"] = 1.2
            emitter_config["buoyancyPerTemp"] = 0.04
            emitter_config["burnPerTemp"] = 4
            emitter_config["gravity"] = (0, 0, -60.0)
            emitter_config["constantMask"] = 5.0
            emitter_config["attenuation"] = 0.5
        elif emitter_type == EmitterType.STEAM:
            link = self.root_link
            emitter_config["name"] = "flowEmitterBox"
            emitter_config["type"] = "FlowEmitterBox"
            emitter_config["position"] = (0.0, 0.0, bbox_extent_local[2] * m.STEAM_EMITTER_HEIGHT_RATIO)
            emitter_config["fuel"] = 1.0
            emitter_config["coupleRateFuel"] = 0.5
            emitter_config["buoyancyPerTemp"] = 0.05
            emitter_config["burnPerTemp"] = 0.5
            emitter_config["gravity"] = (0, 0, -50.0)
            emitter_config["constantMask"] = 10.0
            emitter_config["attenuation"] = 1.5
        else:
            raise ValueError("Currently, only EmitterTypes FIRE and STEAM are supported!")

        # Define prim paths.
        # The flow system is created under the root link (under a dummy mesh) so that it automatically updates its pose
        # as the object moves. We put it under a dummy mesh so as not to force write synchronization to the actual
        # physx-tracked links (required when using Fabric), which causes physics issues
        dummy_mesh_path = f"{link.prim_path}/emitter"
        with og.sim.editing_usd():
            lazy.pxr.UsdGeom.Sphere.Define(og.sim.stage, dummy_mesh_path)
        relative_dummy_mesh_path = absolute_prim_path_to_scene_relative(self._scene, dummy_mesh_path)
        mesh = import_frame(self._scene, relative_dummy_mesh_path, f"{self.name}_emitter", geometry=True)
        set_prim_visibility(mesh.prim, False)

        flowEmitter_prim_path = f"{mesh.prim_path}/{emitter_config['name']}"
        flowSimulate_prim_path = f"{mesh.prim_path}/flowSimulate"
        flowOffscreen_prim_path = f"{mesh.prim_path}/flowOffscreen"
        flowRender_prim_path = f"{mesh.prim_path}/flowRender"

        # Define prims and set attributes — all USD edits for this emitter.
        with og.sim.editing_usd():
            stage = og.sim.stage
            emitter = stage.DefinePrim(flowEmitter_prim_path, emitter_config["type"])
            simulate = stage.DefinePrim(flowSimulate_prim_path, "FlowSimulate")
            offscreen = stage.DefinePrim(flowOffscreen_prim_path, "FlowOffscreen")
            renderer = stage.DefinePrim(flowRender_prim_path, "FlowRender")
            advection = stage.DefinePrim(flowSimulate_prim_path + "/advection", "FlowAdvectionCombustionParams")
            smoke = stage.DefinePrim(flowSimulate_prim_path + "/advection/smoke", "FlowAdvectionCombustionParams")
            vorticity = stage.DefinePrim(flowSimulate_prim_path + "/vorticity", "FlowVorticityParams")
            rayMarch = stage.DefinePrim(flowRender_prim_path + "/rayMarch", "FlowRayMarchParams")
            colormap = stage.DefinePrim(flowOffscreen_prim_path + "/colormap", "FlowRayMarchColormapParams")

            self._emitters[emitter_type] = {
                "name": emitter_config["name"],
                "mesh": mesh,
                "link": link,
                "canonical_pose": mesh.get_position_orientation(),
            }

            global _EMITTER_LAYER_COUNTER
            layer_number = _EMITTER_LAYER_COUNTER
            _EMITTER_LAYER_COUNTER += 1

            # Update emitter general settings.
            emitter.CreateAttribute("enabled", lazy.pxr.Sdf.ValueTypeNames.Bool, False).Set(False)
            emitter.CreateAttribute("position", lazy.pxr.Sdf.ValueTypeNames.Float3, False).Set(
                emitter_config["position"]
            )
            emitter.CreateAttribute("fuel", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(emitter_config["fuel"])
            emitter.CreateAttribute("coupleRateFuel", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(
                emitter_config["coupleRateFuel"]
            )
            emitter.CreateAttribute("coupleRateVelocity", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(2.0)
            emitter.CreateAttribute("velocity", lazy.pxr.Sdf.ValueTypeNames.Float3, False).Set((0, 0, 0))
            emitter.CreateAttribute("physicsVelocityScale", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(1.0)
            emitter.CreateAttribute("layer", lazy.pxr.Sdf.ValueTypeNames.Int, False).Set(layer_number)
            simulate.CreateAttribute("layer", lazy.pxr.Sdf.ValueTypeNames.Int, False).Set(layer_number)
            simulate.CreateAttribute("stepsPerSecond", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(
                1 / og.sim.get_sim_step_dt()
            )
            offscreen.CreateAttribute("layer", lazy.pxr.Sdf.ValueTypeNames.Int, False).Set(layer_number)
            renderer.CreateAttribute("layer", lazy.pxr.Sdf.ValueTypeNames.Int, False).Set(layer_number)
            advection.CreateAttribute("buoyancyPerTemp", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(
                emitter_config["buoyancyPerTemp"]
            )
            advection.CreateAttribute("burnPerTemp", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(
                emitter_config["burnPerTemp"]
            )
            advection.CreateAttribute("gravity", lazy.pxr.Sdf.ValueTypeNames.Float3, False).Set(
                emitter_config["gravity"]
            )
            vorticity.CreateAttribute("constantMask", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(
                emitter_config["constantMask"]
            )
            rayMarch.CreateAttribute("attenuation", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(
                emitter_config["attenuation"]
            )

            # Update emitter unique settings.
            if emitter_type == EmitterType.FIRE:
                # Radius is in the absolute world coordinate even though the fire is under the link frame.
                # In other words, scaling the object doesn't change the fire radius.
                if fire_at_meta_link:
                    # TODO: get radius of heat_source_link from metadata.
                    radius = 0.05
                else:
                    bbox_extent_world = (
                        self.native_bbox * self.scale if hasattr(self, "native_bbox") else self.aabb_extent
                    )
                    # Radius is the average x-y half-extent of the object
                    radius = float(th.mean(bbox_extent_world[:2]) / 2.0)
                emitter.CreateAttribute("radius", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(radius)
                simulate.CreateAttribute("densityCellSize", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(radius * 0.2)
                smoke.CreateAttribute("fade", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(2.0)
                # Set fire colormap.
                rgbaPoints = []
                rgbaPoints.append(lazy.pxr.Gf.Vec4f(0.0154, 0.0177, 0.0154, 0.004902))
                rgbaPoints.append(lazy.pxr.Gf.Vec4f(0.03575, 0.03575, 0.03575, 0.504902))
                rgbaPoints.append(lazy.pxr.Gf.Vec4f(0.03575, 0.03575, 0.03575, 0.504902))
                rgbaPoints.append(lazy.pxr.Gf.Vec4f(1, 0.1594, 0.0134, 0.8))
                rgbaPoints.append(lazy.pxr.Gf.Vec4f(13.53, 2.99, 0.12599, 0.8))
                rgbaPoints.append(lazy.pxr.Gf.Vec4f(78, 39, 6.1, 0.7))
                colormap.CreateAttribute("rgbaPoints", lazy.pxr.Sdf.ValueTypeNames.Float4Array, False).Set(rgbaPoints)
            elif emitter_type == EmitterType.STEAM:
                emitter.CreateAttribute("halfSize", lazy.pxr.Sdf.ValueTypeNames.Float3, False).Set(
                    tuple(
                        bbox_extent_local * th.tensor(m.STEAM_EMITTER_SIZE_RATIO, device=bbox_extent_local.device) / 2.0
                    )
                )
                simulate.CreateAttribute("densityCellSize", lazy.pxr.Sdf.ValueTypeNames.Float, False).Set(
                    bbox_extent_local[2].item() * m.STEAM_EMITTER_DENSITY_CELL_RATIO
                )

    def set_emitter_enabled(self, emitter_type, value):
        """
        Enable/disable the emitter prim for fire/steam effect.

        Args:
            emitter_type (EmitterType): Emitter to set
            value (bool): Value to set
        """
        if emitter_type not in self._emitters:
            return
        info = self._emitters[emitter_type]
        mesh = info["mesh"]
        revision = None
        if value:
            # An active effect must follow the link every step, including under Fabric.
            self._sync_emitter_mesh_on_usd(emitter_type=emitter_type)
        elif isinstance(mesh, AuthoredFrame):
            # Many objects never emit. Recheck the authored flag after any stage
            # change, including edits made outside this object and scene restores.
            revision = og.require_simulator().usd_revision
            if revision is not None and info.get("disabled_at") == revision:
                mesh._current_stage()
                return

        enabled = mesh.prim.GetChild(info["name"]).GetAttribute("enabled")
        if value != enabled.Get():
            with og.sim.editing_usd():
                enabled.Set(value)
        elif revision is not None:
            info["disabled_at"] = revision

    def _sync_emitter_mesh_on_usd(self, emitter_type):
        """
        Synchronizes the emitter's pose corresponding to @emitter_type on the USD

        Args:
            emitter_type (EmitterType): Emitter to synchronize
        """
        emitter_info = self._emitters[emitter_type]
        mesh = emitter_info["mesh"]
        link_pose = emitter_info["link"].get_position_orientation()
        position, orientation = T.relative_pose_transform(*link_pose, *emitter_info["canonical_pose"])

        # TODO(#2082): Verify if this is still needed.
        # Actually set the local pose now.
        position = lazy.pxr.Gf.Vec3d(*position.tolist())
        set_prim_attribute(mesh.prim, "xformOp:translate", position)
        orientation = orientation[[3, 0, 1, 2]].tolist()
        xform_op = mesh.prim.GetAttribute("xformOp:orient")
        if xform_op.GetTypeName() == "quatf":
            rotq = lazy.pxr.Gf.Quatf(*orientation)
        else:
            rotq = lazy.pxr.Gf.Quatd(*orientation)
        with og.sim.editing_usd():
            xform_op.Set(rotq)

    def update_visuals(self):
        """
        Update the prim's visuals (texture change, steam/fire effects, etc).
        Should be called after all the states are updated.
        """
        if len(self._visual_states) > 0:
            texture_change_states = []
            emitter_enabled = defaultdict(bool)
            for state_type in self._visual_states:
                state = self.states[state_type]
                if state_type in get_texture_change_states():
                    if state_type == Saturated:
                        for particle_system in self.scene.active_systems.values():
                            if state.get_value(particle_system):
                                texture_change_states.append(state)
                                # Only need to do this once, since soaked handles all fluid systems
                                break
                    elif state.get_value():
                        texture_change_states.append(state)
                if state_type in get_steam_states():
                    emitter_enabled[EmitterType.STEAM] |= state.get_value()
                if state_type in get_fire_states():
                    emitter_enabled[EmitterType.FIRE] |= state.get_value()

            for emitter_type in emitter_enabled:
                self.set_emitter_enabled(emitter_type, emitter_enabled[emitter_type])

            texture_change_states.sort(key=lambda s: get_texture_change_priority()[s.__class__])
            object_state = texture_change_states[-1] if len(texture_change_states) > 0 else None

            # Only update our texture change if it's a different object state than the one we already have
            if object_state != self._current_texture_state:
                self._update_texture_change(object_state)
                self._current_texture_state = object_state

    def _update_texture_change(self, object_state):
        """
        Update the texture based on the given object_state. E.g. if object_state is Frozen, update the diffuse color
        to match the frozen state. If object_state is None, update the diffuse color to the default value. It modifies
        the current albedo map by adding and scaling the values. The final albedo value is
        albedo_value = diffuse_tint * (albedo_value + albedo_add)

        Args:
            object_state (BooleanStateMixin or None): the object state that the diffuse color should match to
        """
        # Compute the add and tint values
        if object_state is None:
            # This restore the albedo map to its original value
            albedo_add = 0.0
            diffuse_tint = th.tensor([1.0, 1.0, 1.0])
        else:
            # Query the object state for the parameters
            albedo_add, diffuse_tint = object_state.get_texture_change_params()

        # Apply the add and tint values
        for material in self.materials:
            if material.albedo_add != albedo_add:
                material.albedo_add = albedo_add

            if not th.allclose(material.diffuse_tint, diffuse_tint):
                material.diffuse_tint = diffuse_tint

    @cached_property
    def articulation_root_path(self):
        has_articulated_joints, has_fixed_joints = self.n_joints > 0, self.n_fixed_joints > 0
        if self.kinematic_only or (not has_articulated_joints and not has_fixed_joints):
            # Kinematic only, or non-jointed single body objects
            return None
        elif not self.fixed_base:
            # This is all remaining non-fixed objects
            # This is a bit hacky because omniverse is buggy
            # Articulation roots mess up the joint order if it's on a non-fixed base robot, e.g. a
            # mobile manipulator. So if we have to move it to the actual root link of the robot instead.
            # See https://forums.developer.nvidia.com/t/inconsistent-values-from-isaacsims-dc-get-joint-parent-child-body/201452/2
            # for more info
            return f"{self.prim_path}/{self.root_link_name}"
        else:
            # Fixed objects that are not kinematic only, or non-fixed objects that have no articulated joints but do
            # have fixed joints
            return self.prim_path

    @property
    def uuid(self):
        """
        Returns:
            int: 8-digit unique identifier for this object. It is randomly generated from this object's name
                but deterministic
        """
        return self._uuid

    @property
    def mass(self):
        """
        Returns:
             float: Cumulative mass of this potentially articulated object.
        """
        mass = 0.0
        for link in self._links.values():
            if isinstance(link, DynamicBodyAPI):
                mass += link.mass

        return mass

    @mass.setter
    def mass(self, mass):
        raise NotImplementedError("Cannot set mass directly for an object!")

    @property
    def volume(self):
        """
        Returns:
             float: Cumulative volume of this potentially articulated object.
        """
        return sum(link.volume for link in self._links.values())

    @volume.setter
    def volume(self, volume):
        raise NotImplementedError("Cannot set volume directly for an object!")

    @property
    def scale(self):
        # Just super call
        return super().scale

    @scale.setter
    def scale(self, scale):
        # call super first
        # A bit esoteric -- see https://gist.github.com/Susensio/979259559e2bebcd0273f1a95d7c1e79
        super(USDObject, type(self)).scale.fset(self, scale)

        # Update init info for scale
        self._init_info["args"]["scale"] = scale

    @property
    def highlighted(self):
        """
        Returns:
            bool: Whether the object is highlighted or not
        """
        return self._highlighted

    @highlighted.setter
    def highlighted(self, enabled):
        """
        Iterates over all owned links, and modifies their materials with emissive colors so that the object is
        highlighted (magenta by default)

        Args:
            enabled (bool): whether the object should be highlighted or not
        """
        # Return early if the set value matches the internal value
        if enabled == self._highlighted:
            return

        for material in self.materials:
            if enabled:
                material.enable_highlight(self._highlight_color, self._highlight_intensity)
            else:
                material.disable_highlight()

        # Update internal value
        self._highlighted = enabled

    def set_highlight_properties(self, color=m.HIGHLIGHT_RGB, intensity=m.HIGHLIGHT_INTENSITY):
        """
        Sets the highlight properties for this object

        Args:
            color (3-array): RGB color for the highlight
            intensity (float): Intensity for the highlight
        """
        self._highlight_color = color
        self._highlight_intensity = intensity

        # Update the highlight properties if the object is currently highlighted
        if self._highlighted:
            self.highlighted = False
            self.highlighted = True

    def get_base_aligned_bbox(self, link_name=None, visual=False, xy_aligned=False):
        """
        Get a bounding box for this object that's axis-aligned in the object's base frame.

        Args:
            link_name (None or str): If specified, only get the bbox for the given link
            visual (bool): Whether to aggregate the bounding boxes from the visual meshes. Otherwise, will use
                collision meshes
            xy_aligned (bool): Whether to align the bounding box to the global XY-plane

        Returns:
            4-tuple:
                - 3-array: (x,y,z) bbox center position in world frame
                - 3-array: (x,y,z,w) bbox quaternion orientation in world frame
                - 3-array: (x,y,z) bbox extent in desired frame
                - 3-array: (x,y,z) bbox center in desired frame
        """
        # Get the base position transform.
        pos, orn = self.get_position_orientation()
        base_frame_to_world = T.pose2mat((pos, orn))

        # Prepare the desired frame.
        if xy_aligned:
            # If the user requested an XY-plane aligned bbox, convert everything to that frame.
            # The desired frame is same as the base_com frame with its X/Y rotations removed.
            translate = base_frame_to_world[:3, 3]

            # To find the rotation that this transform does around the Z axis, we rotate the [1, 0, 0] vector by it
            # and then take the arctangent of its projection onto the XY plane.
            rotated_X_axis = base_frame_to_world[:3, 0]
            rotation_around_Z_axis = th.arctan2(rotated_X_axis[1], rotated_X_axis[0])
            # Must match base_frame_to_world's device explicitly (og.sim.device, via get_position_orientation()
            # above). th.stack (not th.tensor, which mishandles a list mixing plain numbers and a 0-d tensor)
            # to build the euler vector from rotation_around_Z_axis's own device/dtype.
            xy_aligned_base_com_to_world = th.eye(4, dtype=th.float32, device=base_frame_to_world.device)
            xy_aligned_base_com_to_world[:3, 3] = translate
            zero = th.zeros_like(rotation_around_Z_axis)
            xy_aligned_base_com_to_world[:3, :3] = T.euler2mat(th.stack([zero, zero, rotation_around_Z_axis]))

            # Finally update our desired frame.
            desired_frame_to_world = xy_aligned_base_com_to_world
        else:
            # Default desired frame is base CoM frame.
            desired_frame_to_world = base_frame_to_world

        # Compute the world-to-base frame transform.
        world_to_desired_frame = th.linalg.inv_ex(desired_frame_to_world).inverse

        # Grab all the world-frame points corresponding to the object's visual or collision hulls.
        points_in_world = []
        if self.prim_type == PrimType.CLOTH:
            particle_contact_offset = self.root_link.cloth_system.particle_contact_offset
            particle_positions = self.root_link.compute_particle_positions()
            particles_in_world_frame = th.cat(
                [particle_positions - particle_contact_offset, particle_positions + particle_contact_offset], dim=0
            )
            points_in_world.extend(particles_in_world_frame.tolist())
        else:
            links = {link_name: self._links[link_name]} if link_name is not None else self._links
            for link_name, link in links.items():
                if visual:
                    hull_points = link.visual_boundary_points_world
                else:
                    hull_points = link.collision_boundary_points_world

                if hull_points is not None:
                    points_in_world.extend(hull_points.tolist())

        # Move the points to the desired frame. points_in_world is a plain Python list (built via
        # .tolist() above), so it needs an explicit device matching world_to_desired_frame's.
        points = T.transform_points(
            th.tensor(points_in_world, dtype=th.float32, device=world_to_desired_frame.device), world_to_desired_frame
        )

        # All points are now in the desired frame: either the base CoM or the xy-plane-aligned base CoM.
        # Now fit a bounding box to all the points by taking the minimum/maximum in the desired frame.
        aabb_min_in_desired_frame = th.amin(points, dim=0)
        aabb_max_in_desired_frame = th.amax(points, dim=0)
        bbox_center_in_desired_frame = (aabb_min_in_desired_frame + aabb_max_in_desired_frame) / 2
        bbox_extent_in_desired_frame = aabb_max_in_desired_frame - aabb_min_in_desired_frame

        # Transform the center to the world frame.
        bbox_center_in_world = T.transform_points(
            bbox_center_in_desired_frame.unsqueeze(0), desired_frame_to_world
        ).squeeze(0)
        bbox_orn_in_world = T.mat2quat(desired_frame_to_world[:3, :3])

        return bbox_center_in_world, bbox_orn_in_world, bbox_extent_in_desired_frame, bbox_center_in_desired_frame

    def dump_state(self, serialized=False):
        """
        Dumps the state of this object in either dictionary of flattened numerical form.

        Args:
            serialized (bool): If True, will return the state of this object as a 1D numpy array. Otherewise, will return
                a (potentially nested) dictionary of states for this object

        Returns:
            dict or n-array: Either:
                - Keyword-mapped states of this object, or
                - encoded + serialized, 1D numerical th.Tensor capturing this object's state
        """
        assert self._initialized, "Object must be initialized before dumping state!"
        return super().dump_state(serialized=serialized)

    def _dump_state(self):
        # Grab state from super class
        state = super()._dump_state()

        # Also add non-kinematic states
        non_kin_states = dict()
        for state_type, state_instance in self._states.items():
            if state_instance.stateful:
                non_kin_states[get_state_name(state_type)] = state_instance.dump_state(serialized=False)

        state["non_kin"] = non_kin_states

        return state

    def _load_state(self, state):
        # Call super method first
        super()._load_state(state=state)

        # Load non-kinematic states
        self.load_non_kin_state(state)

    def load_non_kin_state(self, state):
        # Load all states that are stateful
        for state_type, state_instance in self._states.items():
            state_name = get_state_name(state_type)
            if state_instance.stateful:
                if state_name in state["non_kin"]:
                    state_instance.load_state(state=state["non_kin"][state_name], serialized=False)
                else:
                    log.debug(f"Missing object state [{state_name}] in the state dump for obj {self.name}")

        # Clear cache after loading state
        self.clear_states_cache()

    def serialize(self, state):
        # Call super method first
        state_flat = super().serialize(state=state)

        # Iterate over all states and serialize them individually. Some object states' serialize()
        # returns a device-less (CPU-default) tensor for values that aren't themselves physics state
        # (e.g. a plain bool/int flag) -- normalize every piece to state_flat's device before
        # concatenating, or th.cat below fails whenever physics state lives on CUDA.
        non_kin_state_flat = (
            th.cat(
                [
                    self._states[REGISTERED_OBJECT_STATES[state_name]].serialize(state_dict).to(state_flat.device)
                    for state_name, state_dict in state["non_kin"].items()
                ]
            )
            if len(state["non_kin"]) > 0
            else th.empty(0, device=state_flat.device)
        )

        # Combine these two arrays
        return th.cat([state_flat, non_kin_state_flat])

    def _deserialize_non_kin_states(self, state, idx):
        # Iterate over all states and deserialize their states if they're stateful. When replaying
        # a recording, use its exact order; membership-only filtering is insufficient because
        # taxonomy changes can reorder dependencies as well as add or remove states.
        non_kin_state_dic = dict()
        recorded_order = getattr(self, "_recorded_non_kin_state_order", None)
        if recorded_order is None:
            recorded_names = getattr(self, "_recorded_non_kin_state_names", None)
            state_items = [
                (get_state_name(state_type), state_instance)
                for state_type, state_instance in self._states.items()
                if state_instance.stateful and (recorded_names is None or get_state_name(state_type) in recorded_names)
            ]
        else:
            current_states = {
                get_state_name(state_type): state_instance for state_type, state_instance in self._states.items()
            }
            missing = [state_name for state_name in recorded_order if state_name not in current_states]
            if missing:
                raise ValueError(
                    f"Object {self.name}: recording contains non-kinematic state(s) {missing}, but the replay "
                    "object could not construct them. Refusing to deserialize the remaining row at wrong offsets."
                )
            state_items = [(state_name, current_states[state_name]) for state_name in recorded_order]

        for state_name, state_instance in state_items:
            if state_instance.stateful:
                non_kin_state_dic[state_name], deserialized_items = state_instance.deserialize(state[idx:])
                idx += deserialized_items
            else:
                raise ValueError(
                    f"Object {self.name}: recorded non-kinematic state {state_name!r} is no longer stateful; "
                    "its serialized width cannot be consumed safely."
                )

        return non_kin_state_dic, idx

    def deserialize(self, state):
        # Call super method first
        state_dic, idx = super().deserialize(state=state)

        state_dic["non_kin"], idx = self._deserialize_non_kin_states(state=state, idx=idx)

        return state_dic, idx

    def clear_states_cache(self):
        """
        Clears the internal cache from all owned states
        """
        # Check self._states just in case states have not been initialized yet.
        if not self._states:
            return
        for _, obj_state in self._states.items():
            obj_state.clear_cache()

    def set_position_orientation(
        self, position=None, orientation=None, frame: Literal["world", "parent", "scene"] = "world"
    ):
        """
        Set the position and orientation of the object.

        Args:
            position (None or 3-array): The position to set the object to. If None, the position is not changed.
            orientation (None or 4-array): The orientation to set the object to. If None, the orientation is not changed.
            frame (Literal): The frame in which to set the position and orientation. Defaults to world.
                parent frame: set position relative to the object parent.
                scene frame: set position relative to the scene.
        """
        super().set_position_orientation(position=position, orientation=orientation, frame=frame)
        self.clear_states_cache()

    @classproperty
    def _do_not_register_classes(cls):
        classes = super()._do_not_register_classes
        return classes

    @classproperty
    def _cls_registry(cls):
        # Global robot registry
        global REGISTERED_OBJECTS
        return REGISTERED_OBJECTS
