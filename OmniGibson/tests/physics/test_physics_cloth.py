"""Cloth on Newton (VBD cloth, #2400): rest, hang, drape, fold, pinch, drawer, soak, wipe (C1-C6 X1 X2).

Skipped unless the OmniGibson under test has the Newton VBD cloth (on main since #2400; see README.md).
"""

import pytest
from physics_utils import CLOTH_SKIP_REASON, check_outcome, cloth_backend_available

pytestmark = [pytest.mark.physics_cloth, pytest.mark.skipif(not cloth_backend_available(), reason=CLOTH_SKIP_REASON)]


@pytest.mark.physics_case("c1_rest")
def test_c1_rest(physics_config, run_config):
    """Cloth resting on a table (242 tasks) does not sink, jitter, stretch or slide off."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("c2_hang")
def test_c2_hang(physics_config, run_config):
    """Hanging cloth stretches plausibly (<= 3%); #2377: 28% at stiffness 1 vs 1% at 100 on PhysX."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("c3_drape")
def test_c3_drape(physics_config, run_config):
    """Cloth dropped over a table edge or an object settles stably; Draped (18 tasks) and Overlaid (21 tasks) hold without flicker."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("c4_fold")
def test_c4_fold(physics_config, run_config):
    """A cloth folded in half becomes Folded and stays folded at rest (folded: 34 tasks, unfolded: 7)."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("c5_grasp")
def test_c5_grasp(physics_config, run_config):
    """A two-finger pinch lifts and holds a towel: no slip, no fingers through the cloth."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("c6_inside")
def test_c6_inside(physics_config, run_config):
    """A towel in a drawer that is pushed shut: no explosion, Inside true, drawer closes fully."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("x1_soak")
def test_x1_soak(physics_config, run_config):
    """Saturated: a cloth towel touching water absorbs it; water must come within contact range of cloth."""
    check_outcome(physics_config, run_config(physics_config))


@pytest.mark.physics_case("x2_wipe")
def test_x2_wipe(physics_config, run_config):
    """Wiping a wet table with a towel removes the water; none goes through the tabletop."""
    check_outcome(physics_config, run_config(physics_config))
