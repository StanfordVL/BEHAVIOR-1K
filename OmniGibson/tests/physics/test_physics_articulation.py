"""Joints, containment, grasp, attachment (R5 R6 R7 R8). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("r5_articulation")
def test_r5_articulation(physics_config, run_config):
    """A drawer / door driven into its limits 20 times: no limit overshoot (<=1 cm / 1 deg), Open right at both ends, no explosion."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("r6_inside")
def test_r6_inside(physics_config, run_config):
    """A bowl placed inside a cabinet stays inside and is reported Inside, every time (mirror of the flaky test_inside, judged against geometry)."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("r7_grasp_hold")
def test_r7_grasp_hold(physics_config, run_config):
    """An object squeezed between two fingers, lifted and held for 10 s slips <= 1 cm."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("r8_attached")
def test_r8_attached(physics_config, run_config):
    """An attached object stays rigidly on its carried parent (<= 2 mm), the attachment breaks only above the break force, and AttachedTo agrees with the joint and the geometry."""
    check_outcome(physics_config, run_config(physics_config))
