"""Sim monitor: CPU MuJoCo copies of the grasp training env, synced to the real arm and rolled out.

vision/run.sh --sim-monitor starts it with --manipulation grasp | sequence. client.py runs in the
real loop (sends every policy tick to the worker process, takes results before FoundationPose,
draws and logs them); worker.py is the separate process (syncs instances at rate_hz, rolls the
grasp policy out in each on a pool of processes, sends the predicted success rate back). The
model comes from export_model.py (env wxai_mjlab); sim.py, dr.py and rollout.py are plain
mujoco + numpy, so the worker runs in the vision env. replay.py feeds a saved run's
policy_log.jsonl through the same client and worker without the arm. config.yaml has the
settings.
"""
