"""Stable class names for saved USD handles, without importing their implementations."""

# Older scene records use these public modules. Resolve only the original
# (module, class) pairs so a user class with the same name is unaffected.
PRIM_CLASSES = {
    "BasePrim": ("prim_base", "legacy_base"),
    "ClothPrim": ("cloth_prim", "handles"),
    "EntityPrim": ("entity_prim", "legacy"),
    "GeomPrim": ("geom_prim", "handles"),
    "JointPrim": ("joint_prim", "legacy"),
    "RigidPrim": ("rigid_prim", "legacy"),
    "RigidDynamicPrim": ("rigid_dynamic_prim", "legacy"),
    "RigidKinematicPrim": ("rigid_kinematic_prim", "legacy"),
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
IMPLEMENTATION_MODULES[("omnigibson.systems.micro_particle_system", "PhysxParticleInstancer")] = (
    "omnigibson.physics_backends.physx_particles"
)
SAVED_MODULES = {(new, name): old for (old, name), new in IMPLEMENTATION_MODULES.items()}
