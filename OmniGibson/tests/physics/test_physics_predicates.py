"""Task predicates: Filled calibration, particle-count thresholds, flicker at rest (S1 S2 S3). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("s1_filled_calibration")
def test_s1_filled_calibration(physics_config, run_config):
    """Filled (406 tasks) is true exactly when the container holds more than 20% of its interior volume of water; water outside the container must not count."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("s2_count_threshold")
def test_s2_count_threshold(physics_config, run_config):
    """Contains / Covered with 0, 1, 5, 50 particles: is the 1-particle threshold sensible?"""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("s3_flicker")
def test_s3_flicker(physics_config, run_config):
    """With nothing moving, every task predicate keeps its value: a single flicker can end an episode as success or failure by accident."""
    check_outcome(physics_config, run_config(physics_config))
