"""USD import, authoring and public stage handles."""

import os
from typing import TYPE_CHECKING

import omnigibson as og

if TYPE_CHECKING:
    from og_newton_runtime.importer import AssetImporter

# Inheritance is selected at import time, before the application sets the backend macros.
PHYSICS_EQUIVALENT = (
    os.environ.get("OMNIGIBSON_NEWTON_PHYSICS_EQUIVALENT") == "1"
    and os.environ.get("OMNIGIBSON_PHYSICS_BACKEND") == "newton"
    and os.environ.get("OMNIGIBSON_RENDER_BACKEND") == "none"
)
NATIVE_ASSETS = PHYSICS_EQUIVALENT or os.environ.get("OMNIGIBSON_NEWTON_NATIVE_ASSETS") == "1"


def get_asset_importer(stage=None) -> "AssetImporter | None":
    """Only the active simulator's stage owns registered physics inputs."""
    sim = og.sim
    if stage is not None and stage != getattr(sim, "stage", None):
        return None
    return getattr(getattr(sim, "physics_backend", None), "asset_importer", None)
