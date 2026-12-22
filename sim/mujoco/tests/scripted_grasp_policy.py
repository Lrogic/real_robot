"""TEST ONLY: a stand-in for a trained grasp policy. It reads the simulation's state and servos the
TCP to an object-relative grasp, closes and lifts, through the grasp task's own actions (EE deltas
and the binary gripper)."""

import torch

from mjlab.utils.lab_api.math import quat_apply
from tabletop_sim.planning.robot_model import pose_error


class ScriptedGraspPolicy:
  def __init__(self, sim, grasp, stand_off=0.05):
    self.sim, self.stand_off = sim, stand_off
    self.grasp = torch.as_tensor(grasp, dtype=torch.float, device=sim.device).expand(sim.num_envs, 7)
    self.closing = torch.zeros(sim.num_envs, dtype=torch.long, device=sim.device)
    self.near = torch.zeros(sim.num_envs, dtype=torch.bool, device=sim.device)

  def __call__(self, _obs):
    sim, a = self.sim, self.sim.task.action
    new = sim.env.episode_length_buf == 0
    self.near &= ~new
    self.closing[new] = 0
    target = sim.grasp_pose(sim.object_pose, self.grasp)
    tcp = sim.tcp_pose
    before = target.clone()
    ex = torch.tensor([1.0, 0, 0], device=sim.device).expand(len(tcp), 3)
    before[:, :3] -= self.stand_off * quat_apply(target[:, 3:], ex)
    self.near |= pose_error(tcp, before).abs().amax(-1) < 0.02
    e = torch.where(self.near[:, None], pose_error(tcp, target), pose_error(tcp, before))
    arrived = self.near & (e[:, :3].norm(dim=-1) < 0.004) & (e[:, 3:].norm(dim=-1) < 0.08)
    self.closing = torch.where((self.closing > 0) | arrived, self.closing + 1, 0)
    lift = sim.lift_goal - sim.object_pose[:, :3]
    holding, lifting = self.closing > 0, self.closing > 10
    e[:, :3] = torch.where(lifting[:, None], lift, torch.where(holding[:, None], 0.0, e[:, :3]))
    e[:, 3:] = torch.where(holding[:, None], 0.0, e[:, 3:])
    action = torch.zeros(len(tcp), 7, device=sim.device)
    action[:, :3] = (e[:, :3] / a.ee_pos_scale).clamp(-1, 1)
    action[:, 3:6] = (e[:, 3:] / a.ee_rot_scale).clamp(-1, 1)
    action[:, 6] = torch.where(holding, -1.0, 1.0)
    return action


