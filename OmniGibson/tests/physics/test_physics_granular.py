"""Grains and macro particles: repose, grains in a container, diced food, water + rice (G1 G2 M1 X3). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("g1_repose")
def test_g1_repose(physics_config, run_config):
    """Poured grains form a pile whose flank stands at the angle of repose atan(mu_granular) (+-5 deg)."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("g1_static_container")
def test_g1_static_container(physics_config, run_config):
    """A container pre-filled with grains (103 tasks: filled with rice/salt/...) keeps them and keeps Filled while nothing moves."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("m1_diced")
def test_m1_diced(physics_config, run_config):
    """Diced food (macro particles) in a bowl: count conserved, all masses positive (#2065), no creep."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("x3_water_rice")
def test_x3_water_rice(physics_config, run_config):
    """Fluid + granular in one container (64 tasks): stable, both counts conserved, no extra leaking."""
    check_outcome(physics_config, run_config(physics_config))
