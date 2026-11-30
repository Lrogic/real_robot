"""The options and their sequence without an arm: the release goal from the supports, transport's
waypoints on a perfect arm, the success streaks, release's open-and-clear check, hold, and the
sequence's switching.

  /opt/conda-envs/wxai_mjlab/bin/python -m pytest real_robot/manipulation/policy/tests/test_options.py
"""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from manipulation.policy import observations as obs  # noqa: E402
from manipulation.policy.config import ArmConfig  # noqa: E402
from manipulation.policy.object_pose import ObjectPose  # noqa: E402
from manipulation.policy.actions import EeTarget  # noqa: E402
from manipulation.policy.options.base import FAILURE, RUNNING, SUCCESS, Option, OptionStep, TickContext  # noqa: E402
from manipulation.policy.options.goal import CONFIRM, PICK, ReleaseGoal  # noqa: E402
from manipulation.policy.options.grasp.config import GraspConfig  # noqa: E402
from manipulation.policy.options.grasp.option import GraspOption  # noqa: E402
from manipulation.policy.options.hold.option import HoldOption  # noqa: E402
from manipulation.policy.options.release.config import ReleaseConfig  # noqa: E402
from manipulation.policy.options.release.option import ReleaseOption  # noqa: E402
from manipulation.policy.options.sequence import ACTIVE, ARMED, IDLE, PENDING, OptionSequence  # noqa: E402
from manipulation.policy.options.transport.option import TransportConfig, TransportOption  # noqa: E402
from manipulation.policy.robot_state import RobotState  # noqa: E402
from manipulation.policy.symmetry import rotation_angle  # noqa: E402
from manipulation.policy.trust import Trust  # noqa: E402


@pytest.fixture(scope="module")
def arm():
    return ArmConfig.load()


def _rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _robot(T_tcp, gripper=0.01):
    return RobotState(read_at=0.0, header_id=0, header_timestamp_us=0, arm_q=np.zeros(6), arm_qd=np.zeros(6),
                      gripper_q=gripper, gripper_qd=0.0,
                      tcp_xyz_rotvec=np.r_[T_tcp[:3, 3], _rotvec(T_tcp[:3, :3])])


def _rotvec(R):
    from manipulation.policy.actions import matrix_to_rotvec

    return matrix_to_rotvec(R)


def _ctx(pose, T_raw, T_tcp, now=0.0, trust=Trust.VERIFIED, goal=None, robot=True, gripper=0.01, last=None):
    choice, ref = pose.correct(T_raw)
    return TickContext(robot=_robot(T_tcp, gripper) if robot else None, T_raw=T_raw, choice=choice, reference=ref,
                       trust=trust, frame_number=0, now=now, T_compose=T_tcp if robot else None, pose=pose,
                       T_base_goal=goal, last_target=last)


# ----- the release goal ------------------------------------------------------------------


K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])


def _block_at(T_cam_block):
    return SimpleNamespace(name="obj1", center_pose=T_cam_block, to_origin=np.eye(4),
                           bbox=(np.array([-0.0375, -0.0075, -0.0125]), np.array([0.0375, 0.0075, 0.0125])))


def test_goal_is_demonstrated_confirmed_and_read_back(tmp_path):
    path = tmp_path / "release_goal.json"
    with pytest.raises(ValueError, match="--pick-goal"):
        ReleaseGoal(path, pick=False)
    pytest.importorskip("cv2")      # the click hit test (not in wxai_mjlab; the vision env has it)
    goal = ReleaseGoal(path, pick=True)
    T_cam_block = obs.make_T(np.eye(3), [0.0, 0.0, 0.5])      # at the image centre
    X = obs.make_T(np.eye(3), [0.1, 0.2, 0.0])
    goal.click(20, 20, _block_at(T_cam_block), K, X, trusted=True)
    assert goal.state == PICK and "click on the tracked block" in goal.message
    goal.click(320, 240, _block_at(T_cam_block), K, X, trusted=False)
    assert goal.state == PICK and "untrusted" in goal.message
    goal.click(320, 240, _block_at(T_cam_block), K, X, trusted=True)
    assert goal.state == CONFIRM and not goal.ready and np.allclose(goal.T_base_goal, X @ T_cam_block)
    assert not goal.key(ord("s")) and goal.key(13) and goal.ready
    again = ReleaseGoal(path, pick=False)
    assert again.ready and np.allclose(again.T_base_goal, goal.T_base_goal)
    assert json.loads(path.read_text())["tracked_name"] == "obj1"


# ----- transport ---------------------------------------------------------------------------


def _transport(arm, **overrides):
    cfg = replace(TransportConfig.load(arm.options["transport"]), **overrides)
    return TransportOption(cfg, step_time_s=0.05, gripper_closed=arm.gripper_closed)


def test_transport_carries_the_block_to_hover_above_the_goal(arm):
    pose = ObjectPose(np.zeros(3), np.eye(3))
    T_tcp = obs.make_T(_rz(0.3) @ np.diag([1.0, -1.0, -1.0]), [0.30, -0.05, 0.08])   # pointing down
    T_tcp_obj = obs.make_T(np.eye(3), [0.0, 0.0, 0.01])
    goal = obs.make_T(_rz(1.2) @ obs.quat_wxyz_to_matrix([0.7071068, 0.7071068, 0, 0]), [0.30, 0.10, 0.075])
    option = _transport(arm)
    assert option.start(_ctx(pose, T_tcp @ T_tcp_obj, T_tcp)) == "no release goal"
    assert option.start(_ctx(pose, T_tcp @ T_tcp_obj, T_tcp, goal=goal)) is None
    max_dp, max_dr = 0.05 * 0.05, math.radians(30.0) * 0.05
    for i in range(2000):
        step = option.tick(_ctx(pose, T_tcp @ T_tcp_obj, T_tcp, now=0.05 * i, goal=goal))
        if step.status != RUNNING:
            break
        assert np.linalg.norm(step.target.delta_pos) <= max_dp + 1e-12
        assert np.linalg.norm(step.target.delta_rotvec) <= max_dr + 1e-12
        assert not step.target.gripper_open
        option.stepped(step.target)
        T_tcp = step.target.T_base_target          # a perfect arm
    assert step.status == SUCCESS, step.reason
    T_obj = T_tcp @ T_tcp_obj
    target = pose.closest(goal, T_obj[:3, :3]).T
    assert np.allclose(T_obj[:3, 3], target[:3, 3] + [0, 0, option.cfg.hover_height_m], atol=1e-6)
    assert rotation_angle(T_obj[:3, :3], target[:3, :3]) < 1e-6


def test_transport_fails_when_the_block_slips(arm):
    pose = ObjectPose(np.zeros(3), np.eye(3))
    T_tcp = obs.make_T(np.diag([1.0, -1.0, -1.0]), [0.30, -0.05, 0.08])
    goal = obs.make_T(np.eye(3), [0.30, 0.10, 0.075])
    T_obj = T_tcp @ obs.make_T(np.eye(3), [0.0, 0.0, 0.01])
    option = _transport(arm)
    assert option.start(_ctx(pose, T_obj, T_tcp, goal=goal)) is None
    dropped = T_obj.copy()
    dropped[2, 3] -= 0.05
    step = option.tick(_ctx(pose, dropped, T_tcp, goal=goal))
    assert step.status == FAILURE and "moved" in step.reason
    # An untrusted pose is not taken as a slip.
    option.start(_ctx(pose, T_obj, T_tcp, goal=goal))
    assert option.tick(_ctx(pose, dropped, T_tcp, goal=goal, trust=Trust.UNTRUSTED)).status == RUNNING


# ----- policy options and the sequence ------------------------------------------------------


class ZeroActor:
    def __call__(self, vector):
        return np.r_[np.zeros(6), -1.0]


def _grasp(arm, episode_steps=10, success_ticks=3):
    cfg = replace(GraspConfig.load(arm), episode_steps=episode_steps, success_ticks=success_ticks)
    return GraspOption(cfg, ZeroActor(), 1.0)


def _lifted_ctx(pose, option, now=0.0, trust=Trust.UNVERIFIED_OK):
    T = option.initial.copy()
    T[2, 3] = option.goal[2]
    return _ctx(pose, T, obs.make_T(np.eye(3), T[:3, 3]), now=now, trust=trust)


def _block(cfg):
    return cfg.T_base_initial.copy()


def test_grasp_succeeds_after_a_streak_before_its_episode_ends(arm):
    option = _grasp(arm)
    pose = ObjectPose(option.cfg.box_center, option.cfg.T_base_initial[:3, :3])
    T_block = _block(option.cfg)
    T_tcp = obs.make_T(np.eye(3), [0.25, 0.0, 0.17])
    assert option.start(_ctx(pose, T_block, T_tcp, trust=Trust.UNTRUSTED)) is not None
    assert option.start(_ctx(pose, T_block, T_tcp)) is None
    for _ in range(5):          # held ticks (nothing sent) do not count
        step = option.tick(_ctx(pose, T_block, T_tcp))
        assert step.target is not None and step.step == 0
    for i in range(2):
        step = option.tick(_ctx(pose, T_block, T_tcp))
        assert step.status == RUNNING and step.step == i and step.record["success_check"] is False
        option.stepped(step.target)
    # Lifted: two passing ticks, an untrusted one (neither counts nor breaks), a failing one (resets).
    for trust in (Trust.VERIFIED, Trust.UNVERIFIED_OK, Trust.UNTRUSTED):
        assert option.tick(_lifted_ctx(pose, option, trust=trust)).status == RUNNING
    assert option.streak.count == 2
    assert option.tick(_ctx(pose, T_block, T_tcp)).status == RUNNING and option.streak.count == 0
    for _ in range(2):
        assert option.tick(_lifted_ctx(pose, option)).status == RUNNING
    step = option.tick(_lifted_ctx(pose, option))
    assert step.status == SUCCESS and step.target is None and "3 ticks in a row" in step.reason
    assert option.step == 2 < option.cfg.episode_steps


def test_grasp_fails_when_its_episode_runs_out(arm):
    option = _grasp(arm, episode_steps=3)
    pose = ObjectPose(option.cfg.box_center, option.cfg.T_base_initial[:3, :3])
    T_block, T_tcp = _block(option.cfg), obs.make_T(np.eye(3), [0.25, 0.0, 0.17])
    option.start(_ctx(pose, T_block, T_tcp))
    for _ in range(3):
        option.stepped(option.tick(_ctx(pose, T_block, T_tcp)).target)
    step = option.tick(_lifted_ctx(pose, option))     # one passing tick is not a streak
    assert step.status == FAILURE and "no success in 3 steps" in step.reason


def test_release_needs_the_gripper_open_and_the_tcp_clear(arm):
    cfg = replace(ReleaseConfig.load(arm), success_ticks=1)
    option = ReleaseOption(cfg, ZeroActor(), 1.0)
    pose = ObjectPose(np.zeros(3), np.eye(3))
    goal = obs.make_T(np.eye(3), [0.3, 0.0, 0.08])
    held = obs.make_T(np.eye(3), [0.3, 0.0, 0.095])
    T_tcp = obs.make_T(np.diag([1.0, -1.0, -1.0]), [0.3, 0.0, 0.095])
    assert option.start(_ctx(pose, held, T_tcp, goal=goal, gripper=cfg.gripper_closed)) is None
    placed = goal.copy()
    placed[2, 3] += 0.002
    up = T_tcp.copy()
    up[2, 3] += 0.03
    closed = option.tick(_ctx(pose, placed, up, goal=goal, gripper=cfg.gripper_closed))
    assert closed.status == RUNNING and "closed" in closed.record["check"]
    near = T_tcp.copy()
    near[2, 3] = placed[2, 3] + 0.005           # open, but the TCP only ~8 mm from its hold
    assert option.tick(_ctx(pose, placed, near, goal=goal, gripper=cfg.gripper_open)).status == RUNNING
    step = option.tick(_ctx(pose, placed, up, goal=goal, gripper=cfg.gripper_open))
    assert step.status == SUCCESS, step.reason


class ConstActor:
    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float64)

    def __call__(self, vector):
        return self.action


def test_each_policy_option_uses_its_own_action_scales(arm):
    """A release trained with other ee_pos_scale / ee_rot_scale than the grasp steps by its own."""
    action = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0]
    grasp_cfg = replace(GraspConfig.load(arm), ee_pos_scale=0.01, ee_rot_scale=0.05)
    release_cfg = replace(ReleaseConfig.load(arm), ee_pos_scale=0.03, ee_rot_scale=0.2)
    grasp, release = GraspOption(grasp_cfg, ConstActor(action), 1.0), ReleaseOption(release_cfg, ConstActor(action), 1.0)
    T_tcp = obs.make_T(np.diag([1.0, -1.0, -1.0]), [0.3, 0.0, 0.12])
    pose = ObjectPose(grasp_cfg.box_center, grasp_cfg.T_base_initial[:3, :3])
    T_block = _block(grasp_cfg)
    assert grasp.start(_ctx(pose, T_block, T_tcp)) is None
    goal = obs.make_T(np.eye(3), [0.3, 0.0, 0.08])
    held = obs.make_T(np.eye(3), [0.3, 0.0, 0.095])
    rpose = ObjectPose(np.zeros(3), np.eye(3))
    assert release.start(_ctx(rpose, held, T_tcp, goal=goal, gripper=release_cfg.gripper_closed)) is None
    for option, ctx, cfg in ((grasp, _ctx(pose, T_block, T_tcp), grasp_cfg),
                             (release, _ctx(rpose, held, T_tcp, goal=goal, gripper=release_cfg.gripper_closed),
                              release_cfg)):
        T_goal = option.tick(ctx).target.T_base_target
        np.testing.assert_allclose(T_goal[:3, 3] - T_tcp[:3, 3], [cfg.ee_pos_scale, 0.0, 0.0], atol=1e-12)
        assert math.isclose(rotation_angle(T_goal[:3, :3], T_tcp[:3, :3]), cfg.ee_rot_scale, abs_tol=1e-9)


def test_release_start_region_can_be_overridden(arm, tmp_path):
    import yaml

    path = Path(arm.options["release"])
    raw = yaml.safe_load(path.read_text())
    if raw["policy"]["checkpoint"] is not None:
        raw["policy"]["checkpoint"] = str((path.parent / raw["policy"]["checkpoint"]).resolve())
    if not (raw.get("sim") or {}).get("scene") and not Path(raw["policy"]["checkpoint"]).is_file():
        pytest.skip("the release checkpoint (its saved scene and task) is missing")
    for key in ("scene", "task"):
        if raw["sim"].get(key):
            raw["sim"][key] = str((path.parent / raw["sim"][key]).resolve())
    trained = ReleaseConfig.load(arm, path)
    raw["start"] = {"ball_radius": 0.06, "min_height_above_goal": None}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    cfg = ReleaseConfig.load(arm, tmp_path / "config.yaml")
    assert cfg.start_ball_radius == 0.06 and cfg.start_min_height == trained.start_min_height
    goal = obs.make_T(np.eye(3), [0.3, 0.0, 0.08])
    block = obs.make_T(np.eye(3), [0.3, 0.05, 0.085 + trained.start_min_height])
    assert trained.start_problem(block, goal) is not None and cfg.start_problem(block, goal) is None
    raw["start"] = {"ball_radius": 0.02, "min_height_above_goal": 0.03}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="min_height_above_goal < ball_radius"):
        ReleaseConfig.load(arm, tmp_path / "config.yaml")
    raw["start"] = {"radius": 0.02}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="unknown start keys"):
        ReleaseConfig.load(arm, tmp_path / "config.yaml")


def test_hold_sends_the_last_target_fixed():
    pose = ObjectPose(np.zeros(3), np.eye(3))
    hold = HoldOption()
    assert hold.start(_ctx(pose, np.eye(4), np.eye(4))) is not None
    T_last = obs.make_T(_rz(0.4), [0.3, 0.1, 0.12])
    last = EeTarget(T_base_target=T_last, T_base_start=np.eye(4), gripper=0.04, gripper_open=True,
                    clipped=np.ones(6), delta_pos=np.ones(3), delta_rotvec=np.ones(3))
    assert hold.start(_ctx(pose, np.eye(4), np.eye(4), last=last)) is None
    for i in range(20):
        T_tcp = obs.make_T(np.eye(3), [0.3, 0.1, 0.12 - 0.001 * i])     # sagging
        step = hold.tick(_ctx(pose, np.eye(4), T_tcp, trust=Trust.UNTRUSTED))
        assert step.status == RUNNING and np.allclose(step.target.T_base_target, T_last)
        assert np.allclose(step.target.T_base_start, T_last) and step.target.gripper == 0.04
        hold.stepped(step.target)


class Scripted(Option):
    """Starts when allowed; ends with the given status after `ticks` ticks."""

    def __init__(self, name, status=SUCCESS, ticks=2):
        self.name, self.status, self.ticks, self.allow, self.n, self.started = name, status, ticks, True, 0, 0

    def start(self, ctx):
        if not self.allow:
            return "not yet"
        self.n, self.started = 0, self.started + 1
        return None

    def tick(self, ctx):
        self.n += 1
        return OptionStep(status=self.status if self.n >= self.ticks else RUNNING, reason="scripted")


def _seq_ctx():
    pose = ObjectPose(np.zeros(3), np.eye(3))
    return _ctx(pose, np.eye(4), np.eye(4))


def _events(seq, ctx, ticks):
    out = []
    for _ in range(ticks):
        step, events = seq.tick(ctx)
        out += [e["event"] + ("" if "option" not in e else f":{e['option']}") for e in events]
    return out


def test_sequence_advances_on_its_own():
    a, b = Scripted("a"), Scripted("b")
    seq = OptionSequence([a, b])
    ctx = _seq_ctx()
    assert seq.tick(ctx) == (None, [])        # idle: nothing ticks
    seq.arm()
    events = _events(seq, ctx, 2)
    assert events == ["episode_start", "option_start:a", "option_end:a"] and seq.phase == PENDING
    assert _events(seq, ctx, 1) == ["option_start:b"] and seq.phase == ACTIVE and seq.active is b
    assert _events(seq, ctx, 1) == ["option_end:b"] and seq.phase == ACTIVE   # the session ends it
    assert [e["event"] for e in seq.end("done")] == ["episode_end"] and seq.phase == IDLE


def test_safe_sequence_waits_for_try_start():
    a, b = Scripted("a", ticks=1), Scripted("b")
    seq = OptionSequence([a, b], safe=True)
    ctx = _seq_ctx()
    seq.arm()
    _events(seq, ctx, 1)
    assert seq.phase == PENDING
    assert _events(seq, ctx, 5) == [] and b.started == 0
    b.allow = False
    assert seq.try_start(ctx)[0] == "not yet" and seq.phase == PENDING
    b.allow = True
    problem, events = seq.try_start(ctx)
    assert problem is None and [e["event"] for e in events] == ["option_start"] and seq.active is b


def test_failure_does_not_advance_and_only_one_option_runs():
    a, b = Scripted("a", status=FAILURE), Scripted("b")
    seq = OptionSequence([a, b])
    ctx = _seq_ctx()
    a.allow = False
    seq.arm()
    assert _events(seq, ctx, 3) == [] and seq.phase == ARMED and seq.waiting == "not yet"
    a.allow = True
    assert _events(seq, ctx, 2) == ["episode_start", "option_start:a", "option_end:a"]
    assert seq.phase == ACTIVE and seq.active is a and b.started == 0
    assert seq.end("a failed")[0]["option"] == "a"


def _stalled_transport(arm, start_region, settle_steps=40):
    """Transport on an arm that follows the command but stops 8 mm above the final waypoint."""
    pose = ObjectPose(np.zeros(3), np.eye(3))
    T_tcp = obs.make_T(np.diag([1.0, -1.0, -1.0]), [0.33, -0.005, 0.02])
    T_tcp_obj = obs.make_T(np.eye(3), [0.0, 0.0, 0.0])
    goal = obs.make_T(np.eye(3), [0.305, -0.14, 0.073])
    option = TransportOption(TransportConfig.load(arm.options["transport"]), 0.05, arm.gripper_closed, start_region)
    assert option.start(_ctx(pose, T_tcp @ T_tcp_obj, T_tcp, goal=goal)) is None
    floor = option.waypoints[-1][2, 3] + 0.008
    for i in range(2000):
        step = option.tick(_ctx(pose, T_tcp @ T_tcp_obj, T_tcp, now=0.05 * i, goal=goal))
        if step.status != RUNNING:
            return step, i
        option.stepped(step.target)
        T_tcp = step.target.T_base_target.copy()
        T_tcp[2, 3] = max(T_tcp[2, 3], floor)
    return step, None


def test_transport_ends_where_release_starts_even_if_the_arm_stops_short(arm):
    release = ReleaseConfig.load(arm)
    step, _ = _stalled_transport(arm, release.start_problem)
    assert step.status == SUCCESS and "settled" in step.reason, step.reason
    # Settled outside the release start region: keep waiting, then time out.
    step, _ = _stalled_transport(arm, lambda T_obj, T_goal: "block too far")
    assert step.status == FAILURE and "not at the hover pose" in step.reason


def test_release_starts_only_in_its_start_region(arm):
    release = ReleaseConfig.load(arm)
    goal = obs.make_T(np.eye(3), [0.3, 0.0, 0.08])
    up = lambda dz, dx=0.0: obs.make_T(np.eye(3), [0.3 + dx, 0.0, 0.08 + dz])  # noqa: E731
    assert release.start_problem(up(0.02), goal) is None
    assert "above the goal" in release.start_problem(up(0.005), goal)
    assert "from the goal" in release.start_problem(up(0.02, dx=0.05), goal)


def test_release_observes_its_last_sent_action(arm):
    option = ReleaseOption(ReleaseConfig.load(arm), ZeroActor(), 1.0)
    pose = ObjectPose(np.zeros(3), np.eye(3))
    goal = obs.make_T(np.eye(3), [0.3, 0.0, 0.08])
    held = obs.make_T(np.eye(3), [0.3, 0.0, 0.1])
    T_tcp = obs.make_T(np.diag([1.0, -1.0, -1.0]), [0.3, 0.0, 0.1])
    option.last_action = np.ones(6)
    assert option.start(_ctx(pose, held, T_tcp, goal=goal, gripper=0.0)) is None
    step = option.tick(_ctx(pose, held, T_tcp, goal=goal, gripper=0.0))
    assert np.allclose(step.terms["last_action"], 0)          # zero at the start, as after a reset
    sent = replace(step.target, clipped=np.array([0.2, -1.0, 0.0, 0.0, 1.0, 0.3]))
    option.stepped(sent)
    step = option.tick(_ctx(pose, held, T_tcp, goal=goal, gripper=0.0))
    assert np.allclose(step.terms["last_action"], sent.clipped)


def test_tick_schedule_switches_rate_from_the_last_tick():
    pytest.importorskip("cv2")      # session.py needs it (the vision env has it)
    from manipulation.policy.session import TickSchedule

    schedule = TickSchedule(20.0)
    assert schedule.due(0.0) == (True, False)
    schedule.set_period(0.1)                  # a 10 Hz option started on that tick
    assert schedule.due(0.06)[0] is False and schedule.due(0.1001)[0] is True
    schedule.set_period(0.05)
    assert schedule.due(0.149)[0] is False and schedule.due(0.1501)[0] is True
