"""Trossen WidowX AI from MuJoCo Menagerie (system-identified follower arm).

The follower's D405 camera mount and camera are stripped to get the base arm.
"""

from dataclasses import replace

from tabletop_sim import ASSETS_DIR
from tabletop_sim.embodiments.base import EmbodimentCfg, StiffnessDampingTargets

ARM_JOINTS = tuple(f"joint_{i}" for i in range(6))
GRIPPER_JOINTS = ("left_carriage_joint", "right_carriage_joint")
JOINT_VELOCITY_LIMITS = dict(zip(ARM_JOINTS, (3.375, 3.375, 3.375, 7.0, 7.0, 7.0), strict=True))
"""rad/s, from Trossen's URDF (trossen_arm_description, wxai_base.urdf); the MJCF models have none."""

MENAGERIE_WXAI = EmbodimentCfg(
  name="menagerie_wxai",
  xml_path=ASSETS_DIR / "robots" / "trossen_wxai" / "wxai_follower.xml",
  strip_bodies=("camera_mount_d405",),
  arm_joint_names=ARM_JOINTS,
  gripper_joint_names=GRIPPER_JOINTS,
  gripper_actuator_joint="right_carriage_joint",
  tcp_site="ee_gripper_link",
  finger_bodies=("gripper_left", "gripper_right"),
  finger_outward_axes=((0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
  # Each jaw is welded to its sliding carriage, whose collision mesh is the
  # back of the finger.
  finger_collision_bodies=(("carriage_left", "gripper_left"), ("carriage_right", "gripper_right")),
  ready_joint_pos={
    "joint_0": 0.0,
    "joint_1": 1.38,
    "joint_2": 1.04,
    "joint_3": -1.26,
    "joint_4": 0.0,
    "joint_5": 0.0,
    "left_carriage_joint": 0.026,
    "right_carriage_joint": 0.026,
  },
  # kp-only position actuators (named after their joints); the system-identified
  # damping is on the joints, including the unactuated left carriage.
  stiffness_damping=StiffnessDampingTargets(
    stiffness_actuators=(*ARM_JOINTS, "right_carriage_joint"),
    damping_source="joint",
    damping_joints=(*ARM_JOINTS, *GRIPPER_JOINTS),
  ),
  joint_velocity_limits=JOINT_VELOCITY_LIMITS,
  integrator="euler",
  impratio=10.0,
  cone="elliptic",
)

# Same follower geometry and joint damping, with position-mode gains and effort
# limits matched to the measured controller. The camera mount is still stripped.
MENAGERIE_WXAI_REAL = replace(
  MENAGERIE_WXAI,
  name="menagerie_wxai_real",
  xml_path=ASSETS_DIR / "robots" / "trossen_wxai" / "wxai_follower_real_robot.xml",
)
