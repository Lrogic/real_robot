"""The staged ready move (ready_path.py): lift, turn the base, then the ready pose."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from manipulation.policy.actions import matrix_to_rotvec  # noqa: E402
from manipulation.policy.config import ArmConfig  # noqa: E402
from manipulation.policy.ik import DifferentialIK  # noqa: E402
from manipulation.policy.options.release.config import ReleaseConfig  # noqa: E402
from manipulation.policy.ready_path import ResetPath, StagedReadyMove, StageSendError, plan  # noqa: E402

# The measured joints when the ready move started after the tape release in tape_release5, and
# where the roll hung on the ruler. The plain ready move knocked the roll off.
TAPE_RELEASE5_Q = np.array([-1.10, 0.86, 0.65, 0.51, 0.08, -2.35])
TAPE_RELEASE5_ROLL = np.array([0.276, -0.224, 0.249])


@pytest.fixture(scope="module")
def arm():
    return ArmConfig.load()


@pytest.fixture()
def ik(arm):
    k = arm.sim_ik
    return DifferentialIK(k.model, k.site, k.params, arm.ready_joint_pos)


def _closest(ik, segments, point) -> float:
    """Closest approach (m) of the arm's link and finger bodies to a point along joint-space segments."""
    import mujoco

    m, d = ik.model, mujoco.MjData(ik.model)
    bodies = [i for i in range(m.nbody) if m.body(i).name not in ("world", "base_link")]
    best = np.inf
    for a, b in segments:
        for s in np.linspace(0.0, 1.0, 50):
            d.qpos[ik.qpos_adr] = a + s * (b - a)
            mujoco.mj_kinematics(m, d)
            points = np.vstack([d.xpos[bodies], d.geom_xpos[np.isin(m.geom_bodyid, bodies)]])
            best = min(best, float(np.min(np.linalg.norm(points - point, axis=1))))
    return best


def test_stages_lift_turn_ready(arm, ik):
    path = ResetPath(lift_m=0.08)
    stages, notes = plan(ik, TAPE_RELEASE5_Q, arm.ready_joint_pos, path, 4.0)
    assert [s.name for s in stages] == ["lift", "turn", "ready"], notes
    assert [s.final for s in stages] == [False, False, True]
    lift, turn, ready = stages
    T0, T1 = ik.fk(TAPE_RELEASE5_Q), ik.fk(lift.joints)
    np.testing.assert_allclose(T1[:3, 3] - T0[:3, 3], [0.0, 0.0, 0.08], atol=0.005)
    assert np.degrees(np.linalg.norm(matrix_to_rotvec(T1[:3, :3] @ T0[:3, :3].T))) < 1.0
    # The turn moves joint_0 alone, to the ready pose's.
    np.testing.assert_allclose(turn.joints[1:], lift.joints[1:])
    assert turn.joints[0] == pytest.approx(arm.ready_joint_pos[0])
    np.testing.assert_allclose(ready.joints, arm.ready_joint_pos)
    assert ready.move_time_s == 4.0
    assert lift.move_time_s >= path.min_move_time_s
    assert turn.move_time_s == pytest.approx(abs(TAPE_RELEASE5_Q[0] - arm.ready_joint_pos[0]) / path.joint_speed_rad_s)


def test_staged_move_clears_the_roll(arm, ik):
    """The plain move passes through the roll (radius about 5 cm); the staged one well clear of it."""
    direct = _closest(ik, [(TAPE_RELEASE5_Q, arm.ready_joint_pos)], TAPE_RELEASE5_ROLL)
    stages, _ = plan(ik, TAPE_RELEASE5_Q, arm.ready_joint_pos, ResetPath(lift_m=0.08), 4.0)
    qs = [TAPE_RELEASE5_Q] + [s.joints for s in stages]
    staged = _closest(ik, list(zip(qs[:-1], qs[1:])), TAPE_RELEASE5_ROLL)
    assert direct < 0.04
    assert staged > 0.12


def test_unreachable_lift_is_skipped(arm, ik):
    """Out of reach the lift is left out (noted), and the base still turns first."""
    stages, notes = plan(ik, TAPE_RELEASE5_Q, arm.ready_joint_pos, ResetPath(lift_m=1.0), 4.0)
    assert [s.name for s in stages] == ["turn", "ready"]
    assert notes and notes[0].startswith("lift skipped")


def test_no_turn_when_the_base_is_already_there(arm, ik):
    q = np.array(arm.ready_joint_pos, dtype=np.float64)
    q[1] -= 0.3
    stages, _ = plan(ik, q, arm.ready_joint_pos, ResetPath(lift_m=0.0), 4.0)
    assert [s.name for s in stages] == ["ready"]


def test_from_raw():
    assert ResetPath.from_raw(None, "x") is None
    assert ResetPath.from_raw({}, "x") == ResetPath()
    assert ResetPath.from_raw({"lift_m": 0.05, "turn_base_first": False}, "x").lift_m == 0.05
    with pytest.raises(ValueError, match="unknown reset keys"):
        ResetPath.from_raw({"lift": 0.05}, "x")
    with pytest.raises(ValueError):
        ResetPath.from_raw({"joint_speed_rad_s": 0.0}, "x")


def test_release_configs_reset(arm):
    """The tape release stages its ready move; the jenga release keeps the plain one."""
    root = Path(__file__).resolve().parents[1] / "options" / "release"
    try:
        tape = ReleaseConfig.load(arm, root / "tape" / "config.yaml")
        jenga = ReleaseConfig.load(arm, root / "jenga" / "config.yaml")
    except ValueError as error:
        if "params" in str(error) or "checkpoint" in str(error):
            pytest.skip(f"release checkpoint missing: {error}")
        raise
    assert tape.reset is not None and tape.reset.lift_m == 0.08 and tape.reset.turn_base_first
    assert jenga.reset is None


class FakeArm:
    """Records move_to_ready calls; fail_on: the call index (0-based) that raises."""

    def __init__(self, dry_run=False, fail_on=None):
        self.dry_run, self.fail_on, self.calls = dry_run, fail_on, []

    def move_to_ready(self, joints, gripper, move_time_s):
        if self.fail_on == len(self.calls):
            raise RuntimeError("driver refused")
        self.calls.append((np.array(joints), gripper, move_time_s))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _move(arm_cfg, ik, clock=None):
    return StagedReadyMove(ResetPath(lift_m=0.08), ik, arm_cfg.ready_joint_pos, 0.04, 4.0,
                           clock=clock or Clock())


def test_staged_move_sends_each_stage_on_arrival(arm, ik):
    move, fake = _move(arm, ik), FakeArm()
    event = move.plan(TAPE_RELEASE5_Q)
    assert event["event"] == "ready_path" and event["stages"] == ["lift", "turn", "ready"]
    move.send(fake)
    assert move.take_message().startswith("moving to the ready pose: lift") and move.take_message() is None
    lift = move.stages[0].joints
    assert move.advance(fake, TAPE_RELEASE5_Q) and len(fake.calls) == 1        # not there yet: wait
    assert move.advance(fake, lift + 0.01) and len(fake.calls) == 2            # within tolerance: the turn
    turn = move.stages[0].joints
    assert move.advance(fake, turn) and len(fake.calls) == 3                   # the last stage is sent
    assert not move.pending and not move.advance(fake, turn)                   # the ready check's turn
    assert [g for _, g, _ in fake.calls] == [None, None, 0.04]                 # the gripper moves last
    np.testing.assert_allclose(fake.calls[-1][0], arm.ready_joint_pos)
    assert fake.calls[-1][2] == 4.0


def test_staged_move_times_out_a_stage_that_stops_short(arm, ik):
    clock = Clock()
    move, fake = _move(arm, ik, clock), FakeArm()
    move.plan(TAPE_RELEASE5_Q)
    move.send(fake)
    stage = move.stages[0]
    clock.t = stage.move_time_s + 1.9
    assert move.advance(fake, TAPE_RELEASE5_Q) and len(fake.calls) == 1
    clock.t = stage.move_time_s + 2.1                                         # stage_timeout_s 2.0
    move.advance(fake, TAPE_RELEASE5_Q)
    assert len(fake.calls) == 2


def test_staged_move_waits_for_a_reading_and_dry_run_does_not(arm, ik):
    move, fake = _move(arm, ik), FakeArm()
    move.plan(TAPE_RELEASE5_Q)
    move.send(fake)
    assert move.advance(fake, None) and len(fake.calls) == 1
    dry = FakeArm(dry_run=True)
    move.plan(TAPE_RELEASE5_Q)
    move.send(dry)
    move.advance(dry, None)
    move.advance(dry, None)
    assert len(dry.calls) == 3


def test_failed_send_cancels_the_move(arm, ik):
    move, fake = _move(arm, ik), FakeArm(fail_on=1)
    move.plan(TAPE_RELEASE5_Q)
    move.send(fake)
    with pytest.raises(StageSendError) as error:
        move.advance(fake, move.stages[0].joints)
    assert error.value.stage == "turn" and not move.stages and not move.pending
    move.plan(TAPE_RELEASE5_Q)
    move.cancel()
    assert not move.pending and not move.advance(fake, TAPE_RELEASE5_Q)
