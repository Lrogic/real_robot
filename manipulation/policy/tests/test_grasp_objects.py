"""One grasp config per object (options/grasp/<object>/config.yaml): each loads, names its tracked object
and symmetry, and its checkpoint matches the deployed grasp layout; the arm config has no object.

  /opt/conda-envs/wxai_mjlab/bin/python -m pytest real_robot/manipulation/policy/tests/test_grasp_objects.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from manipulation.policy import controller as ctl  # noqa: E402
from manipulation.policy import observations as obs  # noqa: E402
from manipulation.policy.config import ArmConfig  # noqa: E402
from manipulation.policy.object_pose import ObjectPose  # noqa: E402
from manipulation.policy.options.grasp.config import GraspConfig  # noqa: E402
from manipulation.policy.symmetry import half_turn  # noqa: E402

GRASP_DIR = Path(__file__).resolve().parents[1] / "options" / "grasp"
OBJECTS = sorted(p.parent.name for p in GRASP_DIR.glob("*/config.yaml"))


@pytest.fixture(scope="module")
def arm():
    return ArmConfig.load()


def _load(arm, name) -> GraspConfig:
    path = GRASP_DIR / name / "config.yaml"
    raw = yaml.safe_load(path.read_text())
    checkpoint = (raw.get("policy") or {}).get("checkpoint")
    if checkpoint is None or not (path.parent / checkpoint).resolve().is_file():
        pytest.skip(f"{name}: policy checkpoint {checkpoint} not found")
    return GraspConfig.load(arm, path)


def test_objects_are_jenga_and_tape(arm):
    assert OBJECTS == ["jenga", "tape"]
    assert arm.options["grasp"].parent.parent == GRASP_DIR.resolve()


@pytest.mark.parametrize("name", OBJECTS)
def test_each_object_config_loads_and_its_run_matches(arm, name):
    from manipulation.policy.actor import PolicyActor

    cfg = _load(arm, name)
    assert cfg.mesh_path.is_file()
    assert name in str(cfg.mesh_path)
    pytest.importorskip("torch")
    PolicyActor.load(cfg.checkpoint, cfg)         # raises on any check_run mismatch


def test_jenga_uses_the_box_symmetry_and_tape_none(arm):
    jenga, tape = _load(arm, "jenga"), _load(arm, "tape")
    assert (jenga.symmetry, jenga.tracked_name) == ("box", "obj1")
    assert (tape.symmetry, tape.tracked_name) == ("none", None)
    assert tape.mesh_path.parent.name == "tape_adjusted"
    assert (tape.control_hz, tape.episode_steps) == (10.0, 150)


def test_symmetry_none_keeps_the_tracked_pose():
    pose = ObjectPose(np.zeros(3), np.eye(3), "none")
    flipped = obs.make_T(half_turn([1.0, 0.0, 0.0]), [0.3, 0.0, 0.02])
    choice = pose.restart(flipped, 0)
    assert choice.index == 0 and pose.names[choice.index] == "identity"
    assert np.allclose(choice.T, flipped)
    # The box symmetry would have turned it back upright.
    assert ObjectPose(np.zeros(3), np.eye(3)).restart(flipped, 0).index != 0


def test_arm_config_refuses_an_object_section(tmp_path):
    raw = yaml.safe_load(Path(ArmConfig.load().path).read_text())
    raw["sim_ik"]["model"] = str(ArmConfig.load().sim_ik.model)
    raw["options"] = {k: str(v) for k, v in ArmConfig.load().options.items()}
    raw["object"] = {"tracked_name": "obj1"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="grasp option's config"):
        ArmConfig.load(path)


def test_unknown_symmetry_is_refused(arm, tmp_path):
    src = GRASP_DIR / "tape" / "config.yaml"
    raw = yaml.safe_load(src.read_text())
    raw["object"]["symmetry"] = "cylinder"
    raw["policy"]["checkpoint"] = str((src.parent / raw["policy"]["checkpoint"]).resolve())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    if not Path(raw["policy"]["checkpoint"]).is_file():
        pytest.skip("tape checkpoint not found")
    with pytest.raises(ValueError, match="object.symmetry"):
        GraspConfig.load(arm, path)


def test_a_sequence_refuses_a_grasp_of_another_object(arm, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")        # session.py draws with OpenCV (the vision env)
    from manipulation.policy.session import build_options

    tape = _load(arm, "tape")
    control = ctl.Controller.from_config(arm, tape.control_hz)
    with pytest.raises(ValueError, match="picks up"):
        build_options(arm, tape, "sequence", control, tmp_path)
