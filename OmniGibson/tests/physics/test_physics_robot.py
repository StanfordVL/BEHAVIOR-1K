"""The R1Pro robot: stand / drive / turn, grasp with the action primitives (B1 B2). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("b1_robot_stand")
def test_b1_robot_stand(physics_config, run_config):
    """R1Pro stands still on the floor (drift <= 1 cm, OnTop true) and its base drives 1 m / turns 90 deg as commanded (distance error <= 5%)."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("b2_robot_grasp")
def test_b2_robot_grasp(physics_config, run_config):
    """R1Pro picks up a bowl, a cup and a box with BEHAVIOR's action primitives as reliably as on PhysX, and the lifted object does not slip (<= 1 cm over 10 s)."""
    check_outcome(physics_config, run_config(physics_config))
