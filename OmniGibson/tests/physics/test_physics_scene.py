"""Full scenes: a room at rest, challenge task initial states (I1 I2). See README.md."""

import pytest
from physics_utils import check_outcome


@pytest.mark.physics_case("i1_scene_rest")
def test_i1_scene_rest(physics_config, run_config):
    """A full room left alone for 30 s stays as loaded: nothing moves > 1 cm, falls out, or loses its OnTop/Inside relation."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("i2_task_init")
def test_i2_task_init(physics_config, run_config):
    """Every BDDL :init condition of a loaded challenge task instance still holds after 10 s of doing nothing."""
    check_outcome(physics_config, run_config(physics_config))
