"""Rigid bodies at rest, stacked, on an incline, dropped (R1 R2 R3 R4 R9). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("r1_rest")
def test_r1_rest(physics_config, run_config):
    """Objects resting on a table (every task's :init) stay put: no drift, spin, jitter or sinking."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("r2_stack")
def test_r2_stack(physics_config, run_config):
    """Stacks (boxes on boxes, bowls nested in bowls) stay stacked at rest: no toppling, sliding or creep."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("r3_friction")
def test_r3_friction(physics_config, run_config):
    """A box on an incline stays put below atan(mu) and slides above it (sliding onset within +-2 deg, no creep > 1 mm/s below the onset)."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("r4_drop")
def test_r4_drop(physics_config, run_config):
    """An object dropped 0.5 m onto a table does not sink into it (<= 1 mm), gains no energy, does not fly off and comes to rest."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("r9_soft_tagged")
def test_r9_soft_tagged(physics_config, run_config):
    """Objects the knowledge base tags softBody but OmniGibson simulates as rigid (dough, glove, bread, cake, sweets) rest on a table like R1: no drift, spin, jitter or sinking."""
    check_outcome(physics_config, run_config(physics_config))
