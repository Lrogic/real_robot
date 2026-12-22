"""The release observation and success check reproduce the release task's relative poses and
box-symmetric goal (tabletop_sim.tasks.common.mdp.symmetry), both actor layouts are built,
the layout is read from a run's params/env.yaml, and the configured release checkpoint matches
its layout.

  /opt/conda-envs/wxai_mjlab/bin/python -m pytest real_robot/manipulation/policy/tests/test_release_obs.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from manipulation.policy import observations as obs  # noqa: E402
from manipulation.policy.config import ArmConfig  # noqa: E402
from manipulation.policy.object_pose import ObjectPose  # noqa: E402
from manipulation.policy.options.release.observations import (  # noqa: E402
    RELEASE_TERMS, RELEASE_TERMS_V1, build_release_obs, closest_goal, release_layout, release_terms)

torch = pytest.importorskip("torch")


def _random_T(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return obs.make_T(obs.quat_wxyz_to_matrix(q), rng.uniform(-0.3, 0.3, size=3))


def _quat(T):
    return torch.tensor(obs.quat_wxyz_from_matrix(T[:3, :3]), dtype=torch.float64)[None]


def test_relative_pose_and_closest_goal_match_the_sim():
    symmetry = pytest.importorskip("tabletop_sim.tasks.common.mdp.symmetry")
    from mjlab.utils.lab_api.math import quat_inv, quat_mul, quat_unique

    rng = np.random.default_rng(0)
    pose = ObjectPose(np.zeros(3), np.eye(3))
    for _ in range(200):
        T_from, T_to = _random_T(rng), _random_T(rng)
        ours = obs.relative_pose(T_from, T_to)
        q = quat_unique(quat_mul(_quat(T_to), quat_inv(_quat(T_from))))[0].numpy()
        assert np.allclose(ours[:3], T_to[:3, 3] - T_from[:3, 3])
        assert np.allclose(ours[3:], q, atol=1e-9) or np.allclose(ours[3:], -q, atol=1e-9)  # w = 0: either sign

        sim = symmetry.closest_symmetric_quat(_quat(T_to).float(), _quat(T_from).float(), "box")[0].double()
        mine = _quat(closest_goal(T_to, T_from, pose))[0]
        assert min(float(torch.abs(sim - mine).max()), float(torch.abs(sim + mine).max())) < 1e-5


def test_spin_z_goal_matches_the_sim():
    symmetry = pytest.importorskip("tabletop_sim.tasks.common.mdp.symmetry")

    rng = np.random.default_rng(1)
    pose = ObjectPose(np.zeros(3), np.eye(3))
    for _ in range(200):
        T_goal, T_obj = _random_T(rng), _random_T(rng)
        sim = symmetry.closest_symmetric_quat(_quat(T_goal).float(), _quat(T_obj).float(), "spin_z")[0].double()
        mine = _quat(closest_goal(T_goal, T_obj, pose, "spin_z"))[0]
        assert min(float(torch.abs(sim - mine).max()), float(torch.abs(sim + mine).max())) < 1e-4


def test_release_vector_layouts():
    pose = ObjectPose(np.zeros(3), np.eye(3))
    T_tcp = obs.make_T(np.eye(3), [0.25, 0.0, 0.17])
    T_obj = obs.make_T(np.eye(3), [0.26, 0.01, 0.13])
    T_goal = obs.make_T(obs.quat_wxyz_to_matrix([0, 0, 0, 1]), [0.27, 0.0, 0.08])  # flip_z of the block
    last = np.array([0.5, -2.0, 0.0, 0.1, 3.0, -0.2])
    terms = release_terms(arm_q=np.zeros(6), arm_qd=np.zeros(6), gripper_q=0.01, gripper_qd=0.0, T_base_tcp=T_tcp,
                          T_base_obj=T_obj, T_base_goal=T_goal, pose=pose, gripper_open=0.04, gripper_closed=0.0,
                          last_action=last)
    v1 = build_release_obs(terms, RELEASE_TERMS_V1, dtype=np.float64)
    assert v1.shape == (obs.layout_dim(RELEASE_TERMS_V1),) == (45,)
    assert np.allclose(v1[31:38], [0.01, 0.01, -0.04, 1, 0, 0, 0])
    # The symmetric goal closest to the block is the block's own orientation here.
    assert np.allclose(v1[38:45], [0.01, -0.01, -0.05, 1, 0, 0, 0])
    v2 = build_release_obs(terms, dtype=np.float64)
    assert v2.shape == (obs.layout_dim(RELEASE_TERMS),) == (44,)
    assert np.allclose(v2[:24], v1[:24]) and np.allclose(v2[24:38], v1[31:45])   # no object_pose
    assert np.allclose(v2[38:], [0.5, -1.0, 0.0, 0.1, 1.0, -0.2])               # last_action, clipped
    del terms["obj_to_goal_pose"]
    assert build_release_obs(terms) is None


def test_release_layout_is_read_from_the_run(tmp_path):
    import yaml

    for layout in (RELEASE_TERMS, RELEASE_TERMS_V1):
        (tmp_path / "params").mkdir(exist_ok=True)
        env = {"observations": {"actor": {"terms": {n: {} for n, _ in layout}}}}
        (tmp_path / "params" / "env.yaml").write_text(yaml.safe_dump(env, sort_keys=False))
        assert release_layout(tmp_path / "model_1.pt") == layout
    (tmp_path / "params" / "env.yaml").write_text(yaml.safe_dump({"observations": {"actor": {"terms": {"x": {}}}}}))
    with pytest.raises(ValueError, match="no release layout"):
        release_layout(tmp_path / "model_1.pt")


def test_release_checkpoint_matches_the_layout():
    from manipulation.policy.actor import PolicyActor
    from manipulation.policy.options.release.config import ReleaseConfig
    from manipulation.policy.options.grasp.config import GraspConfig

    arm = ArmConfig.load()
    cfg = ReleaseConfig.load(arm)
    if cfg.checkpoint is None or not cfg.checkpoint.is_file():
        pytest.skip(f"release checkpoint {cfg.checkpoint} not found")
    cfg.check_matches(GraspConfig.load(arm))
    layout = release_layout(cfg.checkpoint)
    actor = PolicyActor.load(cfg.checkpoint, cfg, layout)
    assert actor.obs_mean.shape == (obs.layout_dim(layout),)
    assert np.isfinite(actor(actor.obs_mean)).all()
