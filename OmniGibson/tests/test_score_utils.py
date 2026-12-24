import json

import pytest

from omnigibson.eval.utils import score_utils
from omnigibson.eval.utils.eval_utils import TEST_INSTANCE_IDS


def _write_public_submission(root, task_name, instance_ids):
    submission_dir = root / "standard.public.team.affiliation.20260101"
    json_dir = submission_dir / "json"
    json_dir.mkdir(parents=True)
    for instance_id in instance_ids:
        result = {
            "q_score": {"final": 1.0},
            "time": {"normalized_time": 1.0},
            "normalized_agent_distance": {"base": 1.0, "left": 1.0, "right": 1.0},
        }
        with open(json_dir / f"{task_name}_{instance_id}_0.json", "w") as f:
            json.dump(result, f)
    return submission_dir


def test_compute_final_q_score_uses_the_ten_reported_public_instances(tmp_path, monkeypatch):
    task_name = "turning_on_radio"
    monkeypatch.setattr(score_utils, "TASK_NAMES_TO_INDICES", {task_name: 0})
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    # Public instance indices 0-9 are the documented reporting set; a full, all-successful run scores 1.0
    submission_dir = _write_public_submission(tmp_path, task_name, TEST_INSTANCE_IDS[:10])
    score_utils.compute_final_q_score(str(submission_dir), str(output_dir))

    with open(output_dir / f"{submission_dir.name}.json", "r") as f:
        overall_scores = json.load(f)["overall_scores"]
    assert overall_scores["q_score"] == pytest.approx(1.0)
    assert overall_scores["task_sr"] == pytest.approx(1.0)

    # Public indices 10-19 are not used for reporting, so their results are not valid submission files
    with open(submission_dir / "json" / f"{task_name}_{TEST_INSTANCE_IDS[10]}_0.json", "w") as f:
        json.dump({}, f)
    with pytest.raises(AssertionError, match="is not a valid evaluation result file"):
        score_utils.compute_final_q_score(str(submission_dir), str(output_dir))
