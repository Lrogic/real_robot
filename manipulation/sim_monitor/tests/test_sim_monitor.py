"""The sim monitor's CPU sim and randomization against the training env, and its tracker, rollouts and
worker process on a saved run.

  cd /home/luka/research && /opt/conda-envs/wxai_mjlab/bin/python -m pytest real_robot/manipulation/sim_monitor/tests

Every test needs the export of the configured grasp option (python -m manipulation.sim_monitor.export_model);
the Warp comparisons need mjlab and CUDA, the replay tests the run folder REPLAY_RUN. Each skips otherwise.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from manipulation.policy.config import ArmConfig  # noqa: E402
from manipulation.policy.options.grasp.config import GraspConfig  # noqa: E402
from manipulation.sim_monitor.config import SimMonitorConfig, model_dir  # noqa: E402
from manipulation.sim_monitor.dr import CpuDomainRandomization, _bounds  # noqa: E402

REPLAY_RUN = REPO / "vision/foundationpose_runs/robust_grasp_tape_move_during"
DR_FIELDS = ("actuator_gainprm", "actuator_biasprm", "dof_damping", "dof_frictionloss", "pair_friction")


@pytest.fixture(scope="module")
def mm():
    from manipulation.sim_monitor.rollout import MonitorModel

    cfg = SimMonitorConfig.load()
    grasp = GraspConfig.load(ArmConfig.load())
    export = model_dir(cfg, grasp.object_name)
    if not (export / "meta.json").is_file():
        pytest.skip(f"no export at {export}")
    return MonitorModel(export, None, None)


def _warp_env(mm, num_envs: int, difficulty: float):
    pytest.importorskip("mjlab")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from mjlab.envs import ManagerBasedRlEnv
    from tabletop_sim.scene import load_task_config
    from tabletop_sim.tasks.grasp.env_cfg import make_grasp_env_cfg_from_configs

    from manipulation.sim_monitor.export_model import load_scene

    task = json.loads((mm.dir / "task_export.json").read_text())
    task["curriculum"].update(enabled=True, initial_difficulty=difficulty, max_difficulty=max(difficulty, 1e-6))
    for key in ("persistent_bias", "per_step"):
        task["domain_randomization"]["object_pose_noise"][key]["enabled"] = False
    path = mm.dir / f"task_test_d{difficulty:g}.json"
    path.write_text(json.dumps(task))
    cfg = make_grasp_env_cfg_from_configs(load_scene(mm.grasp), load_task_config(path), None, num_envs)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    return env


@pytest.fixture(scope="module")
def warp_dr(mm):
    """Fields of 512 training resets at difficulty 1, and the export's nominal model."""
    env = _warp_env(mm, 512, 1.0)
    fields = {f: getattr(env.sim.model, f).cpu().numpy().astype(np.float64) for f in DR_FIELDS}
    nominal = {f: np.asarray(getattr(env.sim.mj_model, f), dtype=np.float64) for f in DR_FIELDS}
    yield fields, nominal, env
    del env


def _multipliers(values, nominal):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(nominal != 0, values / nominal, 1.0)


def test_export_nominal_matches_training_model(mm, warp_dr):
    _, nominal, _ = warp_dr
    m = mm.model()
    for f in DR_FIELDS:
        np.testing.assert_allclose(np.asarray(getattr(m, f)), nominal[f], rtol=1e-6, err_msg=f)


def test_cpu_randomization_matches_training(mm, warp_dr):
    """Same fields randomized, same per-entry bounds, similar spread."""
    warp, nominal, _ = warp_dr
    m = mm.model()
    dr = CpuDomainRandomization(m, mm.meta["dr"], 1.0)
    rng = np.random.default_rng(0)
    cpu = {f: [] for f in DR_FIELDS}
    for _ in range(512):
        dr.apply(m, rng)
        for f in DR_FIELDS:
            cpu[f].append(np.asarray(getattr(m, f), dtype=np.float64).copy())
    for f in DR_FIELDS:
        w = _multipliers(warp[f], nominal[f][None])
        c = _multipliers(np.array(cpu[f]), nominal[f][None])
        w_varies, c_varies = np.ptp(w, axis=0) > 1e-6, np.ptp(c, axis=0) > 1e-6
        np.testing.assert_array_equal(w_varies, c_varies, err_msg=f"{f}: randomized entries differ")
        if w_varies.any():
            for stat in (np.min, np.max):
                np.testing.assert_allclose(stat(c, axis=0)[c_varies], stat(w, axis=0)[w_varies], atol=0.03,
                                           err_msg=f"{f} {stat.__name__}")
            # 512 draws each: a mean's standard error is at most ~0.01, so 0.05 is ~4.5 sigma of the difference
            np.testing.assert_allclose(c.mean(0)[c_varies], w.mean(0)[w_varies], atol=0.05, err_msg=f"{f} mean")


def test_bounds_at_difficulty():
    assert _bounds(0.0, (0.7, 1.3)) == (1.0, 1.0)
    assert _bounds(1.0, (0.7, 1.3)) == (0.7, 1.3)
    np.testing.assert_allclose(_bounds(0.5, (0.7, 1.3)), (0.85, 1.15))


def test_cpu_sim_follows_warp_from_the_same_state(mm, warp_dr):
    """Each env's randomized fields and reset state in a CPU instance: same observations at the start,
    and the same trajectory for the first control steps (before contact; contact makes them diverge)."""
    import torch

    _, _, env = warp_dr
    actor = mm.actor
    K = 16
    qpos = env.sim.data.qpos.cpu().numpy()[:K]
    qvel = env.sim.data.qvel.cpu().numpy()[:K]
    fields = {f: getattr(env.sim.model, f).cpu().numpy()[:K] for f in DR_FIELDS}
    obs_w = env.observation_manager.compute()["actor"].cpu().numpy().astype(np.float64)
    insts = []
    for i in range(K):
        inst = mm.instance(1.0)
        for f, v in fields.items():
            getattr(inst.sim.m, f)[:] = v[i]
        inst.sim.set_state(qpos[i], qvel[i], obs_w[i, 24:27] + obs_w[i, 34:37])
        insts.append(inst)
    obs_c = np.array([inst.sim.observe() for inst in insts])
    q_same = np.minimum(np.abs(obs_c - obs_w[:K]), np.abs(obs_c + obs_w[:K]))   # quaternion sign
    assert q_same.max() < 1e-5
    actions = torch.zeros(env.num_envs, 7, device=env.device)
    for _ in range(3):
        a = np.array([actor(o) for o in obs_w])
        actions[:] = torch.tensor(a, dtype=torch.float, device=env.device)
        o, *_ = env.step(actions)
        obs_w = o["actor"].cpu().numpy().astype(np.float64)
        for i, inst in enumerate(insts):
            inst.sim.step(a[i])
    obs_c = np.array([inst.sim.observe() for inst in insts])
    tcp_gap = np.linalg.norm(obs_c[:, 16:19] - obs_w[:K, 16:19], axis=1)
    assert tcp_gap.max() < 1e-4, f"TCP gap after 3 steps {1000 * tcp_gap.max():.3f} mm"


# ----- the tracker, rollouts and worker on a saved run ------------------------------------------


def _replay_ticks(episode):
    log = REPLAY_RUN / "policy_log.jsonl"
    if not log.is_file():
        pytest.skip(f"no run folder {REPLAY_RUN}")
    rows = [json.loads(line) for line in log.open()]
    return [r for r in rows if r.get("event") is None and "tick" in r and r.get("episode") == episode]


def _states(mm, episode):
    from manipulation.sim_monitor.rollout import TickTracker

    if rows_checkpoint(REPLAY_RUN) != mm.meta["checkpoint"]:
        pytest.skip("the replay run used another grasp checkpoint than the export")
    tracker = TickTracker(mm, 0.012)
    states = {}
    for rec in _replay_ticks(episode):
        state = tracker.feed({**rec, "tick_at": rec["mono"]})
        states.setdefault(rec["step"], state)
    return states


def rows_checkpoint(run: Path) -> str:
    return json.loads((run / "policy_log.jsonl").open().readline())["options"]["grasp"]["checkpoint"]


def _predict(mm, state, n=10, seed=0):
    rng = np.random.default_rng(seed)
    horizon = min(state["steps_left"], int(4.0 * mm.meta["control_hz"]))
    ok = []
    for _ in range(n):
        inst = mm.instance(1.0)
        inst.sync(state, rng.uniform(-0.003, 0.003, 2), rng, table_fix=True)
        ok.append(inst.rollout(mm.actor, horizon, mm.meta["lift_threshold"], mm.meta["success_ticks"])["success"])
    return float(np.mean(ok))


def test_episode_7_before_and_after_the_tape_was_moved(mm):
    """robust_grasp_tape_move_during episode 7: the tape was moved 10 cm during steps 3-9 and the
    real grasp never succeeded; with the stale lift goal the sims fail from step 6 on."""
    states = _states(mm, 7)
    assert states[2]["skip"] is None and _predict(mm, states[2]) >= 0.8
    assert states[10]["skip"] is None and not states[10]["fresh"] and states[10]["g_target"] == 0.0
    assert _predict(mm, states[10]) <= 0.2


def test_held_ticks_are_skipped(mm):
    """Episode 8 (real success): the tape is in the hand before the grasp option ends."""
    states = _states(mm, 8)
    skips = [states[s]["skip"] for s in sorted(states)]
    assert skips[0] is None
    assert "object held" in skips
    first_held = skips.index("object held")
    assert all(s is not None for s in skips[first_held:])


def test_worker_process_round_trip(mm):
    """The client starts the worker, sends ticks and gets a result back."""
    import time

    from manipulation.sim_monitor.client import SimMonitorClient

    ticks = _replay_ticks(7)
    if rows_checkpoint(REPLAY_RUN) != mm.meta["checkpoint"]:
        pytest.skip("the replay run used another grasp checkpoint than the export")
    client = SimMonitorClient(SimMonitorConfig.load(rate_hz=5.0), None, None, None)
    try:
        deadline = time.monotonic() + 60
        while client.ready is None and client.error is None and time.monotonic() < deadline:
            client.poll()
            time.sleep(0.05)
        assert client.error is None and client.ready is not None
        offset = time.monotonic() - ticks[0]["mono"]
        for rec in ticks:
            if rec["step"] <= 12:
                client.on_tick(rec, rec["mono"] + offset)
        result = None
        while time.monotonic() < deadline:
            r = client.poll()
            if r is not None and r.get("step") == 12:
                result = r
                break
            time.sleep(0.05)
        assert result is not None and result["skip"] is None
        assert result["n"] == client.cfg.instances and result["success_rate"] <= 0.2
    finally:
        client.close()
