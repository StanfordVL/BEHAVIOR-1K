"""Water: thin colliders, containers at rest, pouring, tilting, carrying, weight, transfer, faucet, particle add / remove (F0 F1 F3 F4 F4b F5 F6 F7 P1). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("f0_slab_penetration")
def test_f0_slab_penetration(physics_config, run_config):
    """Water resting on a fixed solid slab stays on top of it whatever the slab's thickness: BEHAVIOR containers have bases and walls a few mm thick, so MPM water must not pass through thin colliders."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("f1_static_container")
def test_f1_static_container(physics_config, run_config):
    """Pre-filled container (325 tasks: filled in :init) keeps its water, its level, and Filled for the whole task."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("f3_pour")
def test_f3_pour(physics_config, run_config):
    """Water poured into a pot stays in it (contains / 'pour X into Y' tasks); every particle accounted for: in pot, through the base, through the wall, over the rim, splashed."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("f4_tilt_pour")
def test_f4_tilt_pour(physics_config, run_config):
    """A robot tilting a container of water: spilling starts at the angle geometry predicts (tan theta = (H - h_f) / R), not earlier."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("f4b_carry")
def test_f4b_carry(physics_config, run_config):
    """Water in a container carried with horizontal acceleration a: the free surface tilts by atan(a/g), so spilling while a robot carries a filled container follows physics."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("f5_water_weight")
def test_f5_water_weight(physics_config, run_config):
    """Two-way coupling: the water's weight shows up in the force the container's support carries (manipulation and stability depend on it)."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("f6_transfer")
def test_f6_transfer(physics_config, run_config):
    """Pouring from one container into another moves the water (filled / contains as goal conditions): >= 90% transferred."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("f7_faucet")
def test_f7_faucet(physics_config, run_config):
    """A running faucet (insource, 291 tasks) gives a steady stream that a container below can catch; the particle count stays bounded."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("p1_particle_add_remove")
def test_p1_particle_add_remove(physics_config, run_config):
    """Adding or removing particles (faucets, emitters, drains, removers) does not change the velocity of the other particles: untouched water keeps falling as before."""
    check_outcome(physics_config, run_config(physics_config))
