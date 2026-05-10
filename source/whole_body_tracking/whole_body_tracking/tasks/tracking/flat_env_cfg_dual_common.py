from __future__ import annotations

from whole_body_tracking.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG


DUAL_G1_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]


def apply_dual_g1_setup(cfg):
    """Shared G1 setup for dual-robot object-carrying tasks.

    This keeps box/table tasks consistent: same robot assets, same action scale,
    same anchor body, and same reference body order.
    """
    cfg.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.scene.robot2 = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot2")

    try:
        p0 = cfg.scene.robot.init_state.pos
        cfg.scene.robot2.init_state.pos = (p0[0], p0[1] + 1.0, p0[2])
    except Exception:
        cfg.scene.robot2.init_state.pos = (0.0, 1.0, 0.0)

    cfg.actions.joint_pos.scale = G1_ACTION_SCALE
    cfg.actions.joint_pos2.scale = G1_ACTION_SCALE

    for cmd in [cfg.commands.motion, cfg.commands.motion2]:
        cmd.anchor_body = "torso_link"
        cmd.body_names = DUAL_G1_BODY_NAMES
