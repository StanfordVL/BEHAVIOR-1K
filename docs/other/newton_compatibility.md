# Removing compatibility code from the Newton asset path

Use this checklist with [Newton asset import and object lifetimes](newton_assets.md). It covers
the compatibility code the native asset path shares with other backends, existing datasets and
editing tools. Update the relevant entry when changing a fallback. Record its consumer, the
failure it prevents, the replacement and the tests that permit its removal.

Disabling a backend only ends that backend's use of a class. A historical file can still name
the class, and an external script may still use its editing API. Track these dependencies separately.
File names below are relative to `OmniGibson/omnigibson` unless otherwise specified.

## Backend selection and imports

| Owner | Consumer and behavior | Before removal |
| --- | --- | --- |
| `usd/__init__.py`, `objects/usd_object.py`, `objects/newton_entity.py`, `sensors/sensor_base.py` | The native flag selects the object and sensor bases at import time. Native objects, joints and dynamic links check the owning stage before sharing a physics view. Native loading requires Newton with rendering disabled. Other modes use the original entity and transform interfaces. | Migrate each supported renderer and physics backend. Test both settings in fresh processes and check same-path replacements with active body and joint views. Keep the guard against unsupported combinations until they work. |
| `usd/handles.py`, `usd/legacy_base.py`, `usd/legacy.py` | Persistent BasePrim ownership is confined to explicit edits, rendering, standalone records and the compatibility hierarchy. Initialization and serialization are shared through EntityState. Ordinary native loading and simulation can run without importing these modules. | Switch concrete type checks to the shared interfaces in the linked guide. Migrate direct constructors and saved records before dropping the classes. Keep the shared methods. |
| `physics_backends/physx_particles.py`, `systems/micro_particle_system.py`, `usd/records.py` | Only PhysX instantiates the USD point instancer. An explicit historical import or archived class name still resolves to this implementation. | Verify old archives and downstream imports before retiring the old spelling. Keep the implementation until PhysX particle systems are retired. |
| `usd/surface.py`, `usd/material.py`, `simulator.py` | Standalone fluid colors use the same preset parser and blend as material users. The simulator clears the material registry only if the material module was loaded. | Preserve missing-preset fallback, per-fluid overrides, opacity and cleanup of explicitly edited materials across resets. |
| `__init__.py`, `prims/__init__.py` | The original object hierarchy imports its classes directly from `usd.legacy`. PhysX cloth walls use `usd.handles.XFormPrim`. Older scripts can still access `og.prims` and its submodules on demand. Native mode skips that automatic package lookup. | Remove these lazy exports once users have migrated both class and module access. Check imports with the old package disabled, then allow explicit access and verify class identity. Exercise temporary cloth walls under Kit. |
| `prims/`, `entities/{articulation,rigid,joint}.py`, `usd/cloth.py` | Old module exports include public types, macro objects and some private helpers. Module macros still use the previous paths. | Search external tools, tests and configuration files. Migrate the macro namespace and check path validation before deleting any files. Run the import boundary test separately from legacy import tests. |
| `usd/stage.py`, `usd/entity.py`, `entities/state.py` | During import, `.prim` reads the borrowed `_authoring` node. A finally block releases it. Later edits resolve the owning stage and path. A stage listener retires the shared address on deletion or deactivation. Native cameras register only after setup. Kit needs the registration earlier to count viewports. EntityState manages scene membership, setup and rollback. The legacy loader still retains a node after loading. A legacy handle overrides address validation and keeps the prim for editors and PhysX particle instancers. | Pass the node directly to any remaining authoring callbacks before retiring temporary access. Replace explicit edit handles only after verifying identity, refresh, unload, stage replacement, reactivation, repeated removal and exception cleanup. |
| `entities/articulation.py`, `entities/dynamic.py`, `entities/joint.py`, `simulator.py` | The shared API still calls `sync_physx_to_fabric`. Sleep state, kinematic children and authored transforms affect reset behavior. | Inspect the implementation on each backend. Keep authored solver attributes available to editors and saved assets. Check those attributes, the loaded state and the first simulated state before changing synchronization or authoring. |

Native sensors use `TransformAPI` directly. Keep `SpatialEntity` and `NewtonClothLink`
as standalone constructor names while archives may refer to them. Replace those
names only after testing reconstruction of previously saved objects.

### Type declarations and optional imports

Some USD extension builds declare the return types of prim queries as `None`. The protocols in
`usd/stage.py` describe the subset used by a loaded binding. They exist only during type checking.
`require_prim` returns the supplied prim after rejecting an unbound reference. It allocates no
wrapper. Remove the local declarations when the supported USD stubs expose the queried types.

Type checking follows the native object and sensor bases. Runtime selection still depends on
the environment setting. The physics view casts in `entities/dynamic.py` and
`entities/articulation.py` reflect the Torch frontend selected by both supported backends.
Revisit them before adding a different tensor frontend. The cloth remesher resolves PyMeshLab
through the standard lazy importer so unrelated scenes do not load its native plugins.

## Saved files and asset versions

| Owner | What would break | Exit condition |
| --- | --- | --- |
| `usd/records.py`, `utils/python_utils.py` | Fourteen exact module and class pairs let older readers reconstruct individual handles. Reading these records may explicitly load compatibility classes. Matching the class name alone would redirect unrelated user classes. | Migrate both directions. Retire old writers and readers independently. Test another save after restoration, standalone low-level records, user classes with matching names and complete scenes. |
| `scenes/scene_base.py`, `entities/articulation.py` | Older records can omit versions, use flat registries, omit the scene pose, or use named joint dictionaries. Position and velocity vectors depend on view order. | Convert the oldest supported files. Preserve scene rebasing, version checks, joint order, sleep and the next action after restore. |
| `physics_backends/newton_backend.py` | `NewtonArticulationHandle.set_joint_positions` clamps positions to model limits, including during restore. A physics step can leave a finger slightly outside its limit. Loading that snapshot can change its position on both paths. | Preserve the existing limit policy when migrating the loader. Compare in-range values exactly and check an out-of-range value against the same limit on both revisions. Treat any change to that policy as a separate physics decision. |
| `robots/robot.py`, `objects/usd_object.py` | Old assisted grasps only stored a past contact position. Recovery estimates the current anchor from the end effector. Final names and file hashes are copied back to constructor records. | Exercise old fixed and spherical grips after motion. Move name and hash persistence to a versioned record before removing those writes. |
| `usd/cloth.py`, `entities/articulation.py` | A cloth with only the default configuration can require remeshing. Import also handles the older mesh hierarchy. | Compare topology, vertex order, attachments, constraints, particle state and restore with migrated assets. Preserve forced remeshing and scale handling. |
| `objects/dataset_object.py`, `objects/usd_object.py` | The `dsrcyt` asset needs a mirrored attachment before topology is counted. The source asset and its composed instance can have different joints. | Verify corrected assets and supported older versions. Preserve both sets of topology checks, root choice and attachment order in any shared importer. |
| `object_states/toggle.py`, `object_states/particle_modifier.py` | Both `mesh_0` and `visuals/mesh_0` occur in existing files. | Convert old assets and check marker reuse, projection geometry, overlap and deletion. |
| `physics_backends/base.py` | JSON decodes local particle poses on the host. A nonempty batch moves to the scene transform device once for positions and once for orientations. Existing on-device tensors retain their storage. The per-particle arithmetic is unchanged. | If archive decoding changes, test host tensors and old JSON files as well as in-memory state. Compare particle counts, placement, velocities, empty systems and subsequent steps on the real device. |

When testing JSON particle restoration, start a fresh process with the normal scene fixture.
The fixture sets `USE_GPU_DYNAMICS` before the first simulator starts. If a different test starts
the simulator with the flag off, `Scene._load_scene_prim_with_objects` skips saved water even on
Newton. The device transfer above only runs for systems that the scene actually restores.
Check both configurations separately before changing which systems load from an archive.

## Ordered assembly and the stage importer

See [headless loading](newton_loading.md) for the mode matrix, dependencies and rollback.
The shared stage remains the authoring surface. An ordered mixed build may still use
in-memory rigid inputs. Counting every mixed build as a stage import would hide the
difference between an assembly decision and an input reread.

| Owner | Consumer and behavior | Before removal |
| --- | --- | --- |
| `physics_backends/newton_backend.py` | The stage importer supports stock Newton, visual meshes and the original bindings. The in-memory path needs the companion Newton APIs. | Confirm the minimum supported package and test the mode matrix, visual recording and renderer consumers before dropping the stage path. |
| `objects/usd_object.py`, `../og_newton_runtime/exports.py` | Custom hooks see the expected file and composition. Failed previews and unavailable workers use owner-side preparation. | Exercise a hook between normal objects, a source edit preserving its timestamp, cancellation, a lost worker and a failed owner retry. Keep synchronous loading on unsupported platforms. |
| `../og_newton_runtime/batch.py`, `../og_newton_runtime/importer.py` | Interdependent roots, shared materials, external joints and edits can invalidate an early read. | Prove identical placement, bindings and joint ownership across edits, ancestor changes, removal and same-path replacement before widening capture. |
| `../og_newton_runtime/importer.py`, `systems/macro_particle_system.py` | Mixed scenes interleave cloth, particles and rigid objects. Particle membership is refreshed at assembly. | Compare fluid ranges, cloth attachments, body maps and ordered contacts through add, remove, restore and transition rules. Preserve real cutting and cleaning outcomes. |
| `physics_backends/newton_backend.py` | First-model reuse is limited to the initial import. Dirty inputs and particle changes force rebuilding. Recording uses a separate visual snapshot with current body rows. | Verify startup with and without robots, fresh model generations after edits, renderer snapshots and repeated restores. |

## Newton model boundaries

| Owner | Contract | Checks before changing it |
| --- | --- | --- |
| `../og_newton_runtime/entities.py`, `physics_backends/newton_backend.py` | Newton 1.9 finalizes the builder's ordered joint and shape arrays. The backend reads that host topology once. Scalar and batch pose writers preserve their original first and last match respectively when more than one free joint names a body. | On Newton upgrades, compare parent, child, type, both offset arrays including their final counts, and shape owners with the device model after each build. Exercise alias paths and joints without paths. |
| `physics_backends/newton_backend.py` | Body handles reject access through an obsolete index. Batch controller views store device rows for one model generation and use current buffers. Different DOF counts retain per-handle padding. | Retain a raw handle across an intermediate build with its path absent. After reuse, verify that the old handle cannot read a pose or edit mass or gravity. Exercise failed rebuilds, mixed layouts and state-buffer swaps. Check targets and efforts before and after restart. |
| `physics_backends/newton_backend.py`, `objects/usd_object.py`, `simulator.py` | The backend invalidates authored frame attachments on USD notifications. Disabled emitters reuse their state only under a tracked revision. Pose updates and active effects still use live state. | Test stopped and playing edits, changes made outside the object, stage recreation, removed links, listener disablement and actual activation. |
| `objects/dataset_object.py` | Drive discovery uses the active composed subtree and retains prismatic then revolute write order. The offline conversion toolkit can import material handles. | Compare nested and inactive joints, drive values, write order and the loaded model. Keep the runtime traversal independent of the offline tools. |

## Public editing and runtime behavior

| Owner | Retained behavior | Checks for a replacement |
| --- | --- | --- |
| `Robot._ag_obj_constraints` in `robots/robot.py` | Each arm keeps a handle issued by the backend. Newton can return a path with no USD joint. PhysX can use an actual joint. | Keep the create and release calls paired. Verify physical and assisted grasps, per-arm release and save and restore. |
| `entities/articulation.py`, `objects/newton_entity.py` | Both hierarchies refresh the link tree and invalidate cached topology and joint limits on explicit replacement. The native path also detaches old bindings. | Add and remove a fixed child on floating and fixed objects. Check the root path, attachment flags, link order and joint limit ordering. Preserve stale handle rejection across a refresh or stage swap. |
| `entities/articulation.py`, `objects/newton_entity.py` | Legacy reset calls each joint. Newton batches velocity and effort writes after validating ownership. Passive velocity targets must survive either reset. | Retire per-joint reset only after matching both state buffers, driven and passive targets, efforts and wake behavior on each backend. Test a stale final joint before writing any joint rows. |
| `entities/joint.py` | Both backends can refresh an articulation view in place. `JointLayout` groups the name, path, index and DOF range from the backend row. Standalone and remapped joints can still resolve the path. A failed refresh clears the range. Access checks `has_dof_metadata` and the current mapping before using it. | Keep this check until both views reject stale ranges themselves. Cover missing roots, path reuse, fixed joints sharing an offset, multiple DOFs and a successful rebind. Compare state, targets and the order of writes. |
| `usd/rigid.py`, `entities/rigid.py`, `usd/geometry.py` | Internal geometry queries read data in shape order. Public mesh dictionaries publish editable handles. A weak reference revokes prior read access on replacement. The legacy loader creates its handles during import. | Compare collision and visual meshes before and after access. Check cache sharing, changed points, invalidation after refresh, unaffected siblings and removal followed by reuse. Retire the eager path only after covering materials and renderers. |
| `usd/transform.py`, `usd/authoring.py`, `scenes/`, `objects/light_object.py` | AuthoredFrame stores transform data. Editable frames and meshes hold a weak reference to their imported data. Deleting a handle or its parent retires both views, even when the path is reactivated later. World-frame lookups can read a pose back from the device. | Keep both references through a delete and reactivation and check that neither can edit the replacement. Check scales, labels, contact filters and pose invalidation across stages. Retain validation and authored writes when replacing lookups. |
| `systems/macro_particle_system.py`, `systems/micro_particle_system.py` | Particle groups share dictionary entries with published particles. Public creation, templates and prototype access expose editable objects. PhysX instancers and material bindings have separate consumers. | Check insertion order, object identity, add and remove, stop, restore, visibility, radii, prototype IDs and trajectories. Check cloth and rigid attachments separately. |
| `object_states/{toggle,particle_modifier,attached_to}.py` | Markers and projection meshes publish on demand. Reading visual_markers publishes a list. Replacing the list or an entry takes effect until the toggle layout changes. Renderers and explicit calls can still use marker colors, overlap queries and material bindings. The retired emitter no longer has a construction path. The public activity flag and cleanup of externally attached projections remain. | Exercise list replacement, item edits and reinitialization, including a layout rebuild before the first read. Check actual toggle kernels, spray, contact, removal and rendered output before dropping the old helpers. |
| `robots/robot.py` | ControllerView recycles controller indices. The native robot checks that it still belongs to the current stage before sending actions, changing enablement, reloading or unregistering controllers. The shared registry and public mapping retain their existing layout. | Keep the check until the controller registry validates the owner of every write. Reuse an index after removal and across stage changes, then verify that the old robot cannot drive or unregister the new one. |
| `controllers/controller_view.py`, `robots/robot.py` | The default input-limit query returns None for unbounded controllers. Robot requests explicit infinities on the active controller device to concatenate mixed groups, then converts to host arrays for the Gym Box. CPU fallback inside a GPU group would break R1Pro. | Keep the default return contract for existing callers. If the action space builder changes, compare dtype, group order, every finite bound and the signs of infinities on NumPy and Torch, including GPU. |
| `sensors/{vision_sensor,scan_sensor}.py`, `objects/usd_object.py` | Camera state works headless. Warp labels and instance segmentation use floor_plane_path to identify the ground without requesting an editable frame. Lidar creation calls Kit. Emitter names resolve relative to the owning mesh. | Test the actual plugins, sensor output, steam and fire. Matching missing-dependency errors only covers failure behavior. |
| `objects/usd_object.py`, `utils/usd_utils.py` | Kit clients receive the Isaac Sim material class. Other render backends use USD directly. Keep runtime handles out of the constructor dictionary that scene archives store. | Retire the Kit branch after verifying the public type requirements, getter and setter behavior, collision mesh binding identity and model friction and restitution across restore. Keep the USD implementation while particles or direct mesh queries use it. |
| `physics_backends/physx_backend.py`, `sensors/scan_sensor.py`, `objects/usd_object.py` | The Kit ground plane constructor, lidar command and material constructor write USD. Each needs its own edit scope. Mesh binding and transform setters already manage their scopes. | Retire each scope with its writer or once the replacement manages synchronization itself. Keep the edit guard enabled and exercise creation, observation, motion and removal in Kit. |
| `physics_backends/{base,physx_backend}.py`, `utils/usd_utils.py` | PhysX cannot create a valid batch view when every rigid link is kinematic. Check each child because a kinematic root may own dynamic links. The pose buffer must still reach the device after a user edit. Newton keeps its batch view. | Remove the PhysX check when its view supports empty selections, or when retiring PhysX. Verify kinematic motion, mixed scenes, tracked children, device poses and ordering across rebuilds. |

## Workarounds that need separate evidence

Several of these predate the native path. An unrelated backend removal gives no evidence that
the original problem is fixed.

| Owner | Trigger and behavior | Test before changing |
| --- | --- | --- |
| `systems/micro_particle_system.py` | The stop callback resets prototype IDs to zero to compensate for incomplete Omniverse resets. Registration spans backends. | Compare stop and restart with zero, one and multiple prototypes on each backend before narrowing registration. |
| `usd/geometry.py` | Volume queries use multiply and sum to avoid an incorrect non-contiguous batched matrix product reported on RTX 5090 with Torch 2.11.0+cu130. | Compare singleton and multi-point results with CPU on affected hardware, including boundary points. |
| `objects/usd_object.py`, `robots/robot.py` | Mobile roots move to the root link to preserve joint order. Finger inference tolerates nonstandard assets. Grasp detection infers ownership from a parent path. | Compare joint order on fixed and mobile robots, nonstandard fingers and nested links. Use explicit ownership before retiring path inference. |
| `object_states/particle_modifier.py` | Projection with overlap rejects nonuniform scales under the existing PhysX restriction. | Verify projected volumes and state effects on each backend before changing the accepted inputs. |
| `physics_backends/newton_backend.py`, `OmniGibson/og_newton_runtime/geometry.py` | The collision cache accepts only validated triangle inputs during stopped native imports. The original path handles unsupported meshes and edited geometry. | Verify reuse across instances, mutation after import, capacity limits, winding and world volume on the same physics context and after rebuilding it. |
| `physics_backends/newton_backend.py` | The convex manifold fix runs before kernel construction. Fluid surface extraction can retry without field smoothing. The MPM constructor temporarily adjusts margins. With cloth it also supplies a distant triangle with velocities to keep cloth out of fluid particles. | Reproduce the original failures on the affected engine, then compare ordered contacts, restored margins, mixed particle trajectories and surface output separately. |
| `action_primitives/curobo.py`, `usd/geometry.py`, `utils/object_utils.py` | Obstacle imports recover world scale from USD after removal of the old scale method. Ground transforms move to CPU for NumPy, and current USD points are converted for Torch bounding boxes. | Compare planner input meshes and poses with edited geometry. Distinguish reference exceptions from successful comparisons. A collector for planner inputs does not exercise trajectory generation. |
| `action_primitives/curobo.py` | The compute capability 12.0 guard keeps only DEFAULT for Tiago and excludes DEFAULT for R1Pro. The older introductory warning disagrees with the code. | Run warmup with each configuration on affected hardware before adjusting the guard. |
| `utils/asset_conversion_utils.py` | Offline Kit conversion uses an empty scene prefix, infers the drive enum, drops dangling geometry references on empty links and converts older numeric-key attribute maps. | Compare resulting paths, drives, geometry, metadata and attribute order on both asset generations. Conversion may outlive the runtime backend. |

## Comparing particle models

Newton 1.9 allocates `particle_colors` with `numpy.empty` and assigns entries from
`particle_color_groups`. A water-only particle model can have no groups. In that case the raw
contents can differ when the same binary restores the same archive twice. Retain the raw digest
and verify that the list of groups is empty before reporting this separately. Compare all particle
positions, velocities, masses, flags, radii, system state and output trajectories. Do not discard
the color array in general. VBD uses the colors for cloth. Compare group membership, ordering
and every assigned value in cloth and mixed cloth-fluid tests.

### Limits of joint scaling

Nonuniform scaling uses each prismatic joint's authored parent frame. All parent links
must resolve within the object before any limits change. This prevents a missing link
from inheriting the preceding joint's scale. World anchors need a separate frame convention
before nonuniform scaling can support them.

## Verification when retiring a dependency

1. Identify the supported versions and remaining callers. Include old files, optional dependencies and external imports.
2. Exercise the original failure before changing code. Keep each removal independent. Record test-only substitutions separately, including the reference version that received a patch.
3. Run the [regression checks](newton_assets.md#regression-checks) in separate processes. Reject legacy package imports and count stage wrappers during native load, step, reset, rebuild, save, restore and teardown. Measure explicit edits separately.
4. Verify old and new files in both directions. Run real renderer and backend tests while those modes are supported. Report missing plugins, skipped cases, existing failures and any data migrations.
5. Compare every build and deterministic replay on the same device. Check model array types, shapes and bytes, body and joint IDs, shape order, inputs, observations, rewards, termination flags and ordered contacts. Report any baseline variability separately. Time fresh processes without the verification probes.
