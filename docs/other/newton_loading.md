# Loading a headless Newton scene

The object hierarchy and the source of the physics model are separate choices.
Set the backend and the flags **before** importing OmniGibson. Use a fresh process
when changing them. The public object, robot and controller interfaces stay the same.

```bash
export OMNIGIBSON_HEADLESS=1
export OMNIGIBSON_PHYSICS_BACKEND=newton
export OMNIGIBSON_RENDER_BACKEND=none
export OMNIGIBSON_NEWTON_NATIVE_ASSETS=1
export OMNIGIBSON_NEWTON_PHYSICS_EQUIVALENT=1
```

| Native assets | Physics equivalent | Object hierarchy | Physics input |
| --- | --- | --- | --- |
| Off | Off | Compatibility classes | Composed USD through the stage importer |
| On | Off | Native entities | Composed USD through the stage importer |
| Either | On | Native entities | Editable Newton inputs and ordered model assembly |

The last row requires the companion Newton changes including
`ModelBuilder.ImportCache`, `newton.usd.RigidReader`, `ModelBuilder.add_rigid_scene`
and the MuJoCo export ordering support. Stock Newton 1.9 supports the first two
rows. The optional MuJoCo Warp change batches collision pair enumeration during
loading. The structured importer also works with stock MuJoCo Warp. Reproducibility
settings are independent of both flags.

For another physics backend or a renderer, unset both flags before startup.
To diagnose a physics input difference, keep native assets enabled and unset
only the physics flag. To compare object lifetimes too, unset both flags.
Use [the object guide](newton_assets.md) for editing and saved records.

## Ownership during a load

1. The scene thread opens the stage, creates objects and invokes callbacks in
   scene order. It owns USD composition, registries, model indices and device buffers.
2. `og_newton_runtime.workers.AssetWorkers` prepares private layers, geometry
   and convex hulls in CPU processes without a CUDA device. Results may arrive
   in any order. `LayerExports` publishes completed references in input order.
   A custom prebuild flushes preceding work before it runs. Objects in the
   same batch may share pending work. Only a successful attachment makes
   that reference available to subsequent loads. Cancellation drops the batch.
   Validate the private layer and composition dependencies on reuse. A muted
   input disables reuse. Failed attachments remove the newly authored node
   and empty ancestors created in the current edit target.
3. `og_newton_runtime.batch.SceneInputs` captures independent sibling roots together.
   Instances, collision groups, external joint endpoints, shared material bindings
   and links that still need schemas are read at their individual import boundary.
   A change to a root or its ancestors discards affected unread inputs.
4. `AssetImporter` tracks the composed inputs and their owners across builds.
   It applies supported pose, scale, material, mass and joint edits to those inputs.
   A structural edit can force another read. The composed topology determines
   whether the world attachment already exists. A failed topology read or
   attachment leaves the previous input registered. A later failure in an
   object callback releases the new owner's input. Authored USD changes remain
   the responsibility of the code that made them. Replacing an ancestor or
   composing a new subtree invalidates affected inputs, materials and particle groups,
   even when USD reports only the parent change.
5. `AssetImporter.prepare` resolves the current roots, particle membership and
   cross-object joints. `og_newton_runtime.assembly.assemble_inputs` appends them
   to the builder. A single rigid batch can group independent trees. Per-body
   ranks restore the object order for MuJoCo export. Mixed scenes place rigid
   assets, cloth and particle groups in order and bind external constraints after
   placement. Both paths produce a temporary `SceneAssembly` for one build.
6. Newton finalizes the model and OmniGibson indexes the current body, joint
   and shape rows. Reacquire views after a rebuild. Keep path identity and the
   model generation when resolving an edit.

This path still needs USD for composition, user edits and invalidated inputs.
It requires no precompiled scene. The physics model omits visual meshes in
physics-only mode. `NewtonBackend.build_visual_snapshot()` collects current visuals
for recording against the active body map. Rendering remains a separate concern.

## What can be reused

| Scope | Check before consumption | Recovery |
| --- | --- | --- |
| Private USD reference | Current source digest, preparation key, dependencies and private output | Reopen and prepare the source. Equal file size and timestamp alone are insufficient. |
| Worker result | Complete output and matching input for this load | Retry a failed export in a private file and atomically replace its target. Propagate a second failure. Published layers are skipped on retry. Release children and partial work at scope exit. |
| Local mesh buffers on the stage path | Same stage, tracked dependencies and compatible variant within the first two builds | Decode the current mesh again after an edit, missed tracking capability or capacity limit. |
| Collision geometry and hulls | Matching numeric inputs, topology and configuration | Recompute changed inputs. Discard unfinished results on cancellation. |
| First stopped model | Same scene, generation, object identities and valid physical inputs | Rebuild after topology, physical scale, dirty joint or mass changes, or when particles require it. |

The source digest covers the authenticated bytes. File identity, size and change
timestamps protect composed dependencies and the private output. Dirty layers
bypass reuse. A customization that accepts a path still observes its saved layer.

Worker startup requires at least 64 entries and an affinity mask containing at
least four CPUs. The pool uses at most three processes. Small loads and systems
without the affinity API keep working on the owner. Later additions and removals
still follow the normal edit and rebuild protocol. Adding physical particles can
change particle ranges. Removing an asset retires its ownership before a later
object can reuse its path.

## Checking an import

Run the [existing scene checks](newton_assets.md#regression-checks) for both object
bindings. With the companion Newton package, repeat the same tests in a new process
with the in-memory importer enabled.

```bash
python -m pytest -q tests/test_geom_extent.py tests/test_object_removal.py tests/test_dump_load_states.py
```

Compare model inputs, ordered contacts and state after each physics substep on the
same device. Exercise cutting, dicing, wiping and particle edits. See the
[compatibility checklist](newton_compatibility.md) for the remaining consumers of
the stage importer.
