"""Solver notifications and rigid collision capture must respect the active model."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omnigibson.physics_backends import newton_backend
from omnigibson.physics_backends.newton_backend import NewtonBackend


@pytest.mark.parametrize(
    "pipeline,render,failed,allowed",
    [
        (None, "none", False, False),
        (SimpleNamespace(), "none", False, False),
        (SimpleNamespace(_unit_scale_sdf_rescaled_host=object()), "none", False, False),
        (SimpleNamespace(_unit_scale_sdf_rescaled_host=None), "kit", False, False),
        (SimpleNamespace(_unit_scale_sdf_rescaled_host=None), "none", True, False),
        (SimpleNamespace(_unit_scale_sdf_rescaled_host=None), "none", False, True),
    ],
)
def test_collision_capture_requires_a_pipeline_without_host_checks(monkeypatch, pipeline, render, failed, allowed):
    monkeypatch.setattr(newton_backend, "gm", SimpleNamespace(RENDER_BACKEND=render))
    backend = object.__new__(NewtonBackend)
    backend._collision_pipeline = pipeline
    backend._rigid_collide_graph_disabled = failed
    assert backend._can_capture_rigid_collision() is allowed


def test_pending_property_edits_are_published_once_before_read():
    import newton

    backend = object.__new__(NewtonBackend)
    solver = backend._solver = Mock(spec=newton.solvers.SolverMuJoCo)
    backend._step_graphs = {"old": object()}
    backend._notify_inertial_properties_changed()
    backend._notify_dof_properties_changed()
    backend._notify_dof_properties_changed()
    solver.notify_model_changed.assert_not_called()
    assert backend._get_mujoco_solver() is solver
    assert backend._step_graphs == {}
    backend._step_graphs["current"] = graph = object()
    backend._flush_model_notifications()
    assert backend._step_graphs["current"] is graph
    solver.notify_model_changed.assert_called_once_with(
        newton.ModelFlags.JOINT_DOF_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
    )
