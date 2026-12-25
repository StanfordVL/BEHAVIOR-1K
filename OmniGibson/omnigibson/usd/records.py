"""Stable class names for saved USD handles, without importing their implementations."""

# Older scene records use these public modules. Resolve only the original
# (module, class) pairs so a user class with the same name is unaffected.
PRIM_CLASSES = {
    "BasePrim": ("prim_base", "legacy_base"),
    "ClothPrim": ("cloth_prim", "handles"),
    "GeomPrim": ("geom_prim", "handles"),
    "XFormPrim": ("xform_prim", "handles"),
}
_MATERIAL_CLASSES = {
    "MaterialPrim": ("material_prim", "material"),
    "OmniPBRMaterialPrim": ("material_prim", "material"),
    "VRayMaterialPrim": ("material_prim", "material"),
    "OmniGlassMaterialPrim": ("material_prim", "material"),
    "OmniSurfaceMaterialPrim": ("material_prim", "material"),
}
IMPLEMENTATION_MODULES: dict[tuple[str, str], str] = {
    (f"omnigibson.prims.{old}", name): f"omnigibson.usd.{new}"
    for name, (old, new) in (PRIM_CLASSES | _MATERIAL_CLASSES).items()
}
SAVED_MODULES = {(new, name): old for (old, name), new in IMPLEMENTATION_MODULES.items()}
