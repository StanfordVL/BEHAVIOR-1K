# Loading a headless Newton scene

The native object hierarchy supports the stock Newton 1.9 stage importer.
Set the backend and the flag before importing OmniGibson.

```bash
export OMNIGIBSON_HEADLESS=1
export OMNIGIBSON_PHYSICS_BACKEND=newton
export OMNIGIBSON_RENDER_BACKEND=none
export OMNIGIBSON_NEWTON_NATIVE_ASSETS=1
```

The scene thread owns composition, object callbacks and model updates. It
can read one robot layer in advance. An edited file, an existing layer or a
composition dependency sends the read back through the ordinary stage path.
Dataset instances can reuse a prepared reference only after checking source
content and the configuration that produced it. Replacement of the private
output, unsaved edits or a change to a composed input invalidate the entry.
The main source uses its content digest. Dependent files and the private
output use file identity, size and change timestamps. A path-based
customization still observes its saved layer. A muted layer cannot supply
a reusable revision. If attaching an asset fails, the scene thread removes
the new prim and empty ancestors it created in the current edit target.
Previously authored parents and opinions on other layers survive the retry.

One environment load can reuse local mesh arrays between the first two
model builds. Stage edits invalidate the affected entries. Transforms,
materials and model indices are resolved for the current build. Load-scoped
buffers and listeners are released on success or failure.

To restore compatibility bindings, unset the native assets flag and restart.
Use [the object guide](newton_assets.md) for editing and saved records.
