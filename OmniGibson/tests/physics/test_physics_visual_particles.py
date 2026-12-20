"""Visual particles (dust): follow a carried plate, wipe, Covered threshold (D1 D2 D3). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("d1_dust_follow")
def test_d1_dust_follow(physics_config, run_config):
    """Dust on a plate moves with the plate when it is carried 0.5 m and turned 90 deg; Covered stays True."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("d2_dust_wipe")
def test_d2_dust_wipe(physics_config, run_config):
    """Wiping a dusty table with a ParticleRemover tool removes the dust it passes over, only that dust, and Covered(table, dust) ends False."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("d3_covered_threshold")
def test_d3_covered_threshold(physics_config, run_config):
    """Covered(obj, dust) is True exactly when at least VISUAL_PARTICLE_THRESHOLD dust particles sit on obj."""
    check_outcome(physics_config, run_config(physics_config))
