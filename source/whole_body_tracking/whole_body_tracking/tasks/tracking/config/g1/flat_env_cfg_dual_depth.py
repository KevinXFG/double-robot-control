from isaaclab.utils import configclass

from whole_body_tracking.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.tracking_env_cfg_dual_twostage import TrackingDualEnvCfg
from whole_body_tracking.tasks.tracking.tracking_env_cfg_dual_depthcamera import (
    TrackingDualEnvCfg as TrackingDualDepthCameraEnvCfg,
)


@configclass
class G1DualFlatDepthCameraEnvCfg(TrackingDualDepthCameraEnvCfg):
    """Dual robots + 2 depth cameras (Robot/Robot2 each one)."""

    def __post_init__(self):
        super().__post_init__()

        # --- spawn two robots in each env ---
        self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot2 = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot2")

        # offset robot2 so they don't overlap at reset
        try:
            p0 = self.scene.robot.init_state.pos
            self.scene.robot2.init_state.pos = (p0[0], p0[1] + 1.0, p0[2])
        except Exception:
            self.scene.robot2.init_state.pos = (0.0, 1.0, 0.0)

        # --- actions ---
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        self.actions.joint_pos2.scale = G1_ACTION_SCALE

        # --- command body set (must match dataset body order) ---
        for cmd in [self.commands.motion, self.commands.motion2]:
            cmd.anchor_body = "torso_link"
            cmd.body_names = [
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

        # 可选：先关掉 debug_vis 提升速度（要看画面再开）
        try:
            self.scene.depth_camera.debug_vis = False
            self.scene.depth_camera2.debug_vis = False
        except Exception:
            pass


# @configclass
# class G1DualFlatEnvCfg(TrackingDualEnvCfg):
#     def __post_init__(self):
#         super().__post_init__()

#         # --- spawn two robots in each env ---
#         self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
#         self.scene.robot2 = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot2")

#         # offset robot2 so they don't overlap at reset
#         try:
#             p0 = self.scene.robot.init_state.pos
#             self.scene.robot2.init_state.pos = (p0[0], p0[1] + 1.0, p0[2])
#         except Exception:
#             # fallback
#             self.scene.robot2.init_state.pos = (0.0, 1.0, 0.0)

#         # --- actions ---
#         self.actions.joint_pos.scale = G1_ACTION_SCALE
#         self.actions.joint_pos2.scale = G1_ACTION_SCALE

#         # --- command body set (must match dataset body order) ---
#         for cmd in [self.commands.motion, self.commands.motion2]:
#             cmd.anchor_body = "torso_link"
#             cmd.body_names = [
#                 "pelvis",
#                 "left_hip_roll_link",
#                 "left_knee_link",
#                 "left_ankle_roll_link",
#                 "right_hip_roll_link",
#                 "right_knee_link",
#                 "right_ankle_roll_link",
#                 "torso_link",
#                 "left_shoulder_roll_link",
#                 "left_elbow_link",
#                 "left_wrist_yaw_link",
#                 "right_shoulder_roll_link",
#                 "right_elbow_link",
#                 "right_wrist_yaw_link",
#             ]

#         # IMPORTANT:
#         # You must set BOTH motion files (robot1 and robot2), e.g. in your Hydra/YAML:
#         #   commands.motion.motion_file:  /path/to/robot1_walk.npz
#         #   commands.motion2.motion_file: /path/to/robot2_walk.npz


# @configclass
# class G1DualFlatWoStateEstimationEnvCfg(G1DualFlatEnvCfg):
#     def __post_init__(self):
#         super().__post_init__()
#         # If you want to remove some proprioception for policy, adjust here.
#         # (These names correspond to ObservationsDualCfg.PolicyCfg)
#         self.observations.policy.base1_lin_vel_w = None
#         self.observations.policy.base1_ang_vel_w = None
#         self.observations.policy.base2_lin_vel_w = None
#         self.observations.policy.base2_ang_vel_w = None


# @configclass
# class G1DualFlatLowFreqEnvCfg(G1DualFlatEnvCfg):
#     def __post_init__(self):
#         super().__post_init__()
#         self.decimation = round(self.decimation / LOW_FREQ_SCALE)
#         self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
