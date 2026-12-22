import json
import math
from types import SimpleNamespace

import pytest
import torch as th

from omnigibson.eval.utils import score_utils
from omnigibson.metrics.agent_metric import AgentMetric


class _StationaryBaseRobot:
    arm_names = ["left", "right"]

    def __init__(self):
        self.step_idx = 0

    def get_position_orientation(self):
        return th.zeros(3), None

    def get_eef_position(self, arm):
        return th.tensor([0.01 * self.step_idx, 0.0, 0.0])


def test_agent_metric_returns_finite_zero_when_base_does_not_move():
    robot = _StationaryBaseRobot()
    env = SimpleNamespace(robot=robot, scene="scene_0")
    metric = AgentMetric(
        {"distance_traveled": 5.0, "left_eef_displacement": 2.0, "right_eef_displacement": 2.0},
        env_accessor=env,
    )
    metric.reset(env)
    for t in range(101):
        robot.step_idx = t
        metric.step(env, None, {}, 0.0, False, False, {})

    res = metric._compute_episode_metrics(env, {})
    assert res["agent_distance"]["base"] == 0.0
    assert res["normalized_agent_distance"]["base"] == 0.0
    assert math.isfinite(res["normalized_agent_distance"]["base"])
    assert math.isclose(res["normalized_agent_distance"]["left"], 2.0, rel_tol=1e-4)
    assert math.isclose(res["normalized_agent_distance"]["right"], 2.0, rel_tol=1e-4)

    # Strict RFC 8259 JSON serialization must succeed without emitting Infinity.
    serialized = json.dumps(res, allow_nan=False)
    assert "Infinity" not in serialized


def test_compute_final_q_score_sanitizes_non_finite_distance_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(score_utils, "TASK_NAMES_TO_INDICES", {"task_a": 0})
    monkeypatch.setattr(score_utils, "TEST_INSTANCE_IDS", [301, 302, 303, 304])
    monkeypatch.setattr(score_utils, "NUM_PUBLIC_TEST_INSTANCES", 2)
    monkeypatch.setattr(score_utils, "NUM_HIDDEN_TEST_INSTANCES", 2)
    monkeypatch.setattr(score_utils, "EVAL_TIMEOUT_MULTIPLIER", 1.5)

    sub_name = "standard.public.team.aff.2026-11-23"
    json_dir = tmp_path / sub_name / "json"
    json_dir.mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # Rollout 301 simulates a legacy result file containing Infinity for base distance.
    for inst, base_score in ((301, float("inf")), (302, 0.8)):
        payload = {
            "q_score": {"final": 1.0},
            "time": {"normalized_time": 1.0},
            "normalized_agent_distance": {"base": base_score, "left": 1.0, "right": 1.0},
        }
        (json_dir / f"task_a_{inst}_0.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.warns(RuntimeWarning, match="Non-finite normalized_agent_distance.base"):
        score_utils.compute_final_q_score(str(tmp_path / sub_name), str(out_dir), final_score_only=True)

    output_file = out_dir / f"{sub_name}.json"
    raw = output_file.read_text(encoding="utf-8")
    assert "Infinity" not in raw
    scores = json.loads(raw)["overall_scores"]
    assert math.isfinite(scores["base_distance_score"])
    assert math.isclose(scores["base_distance_score"], 0.4)
    assert math.isclose(scores["left_distance_score"], 1.0)
    assert math.isclose(scores["right_distance_score"], 1.0)
