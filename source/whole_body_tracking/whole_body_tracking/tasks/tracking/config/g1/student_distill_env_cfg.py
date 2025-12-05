# Copyright (c) 2025, BeyondMimic Project
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
from whole_body_tracking.tasks.tracking.tracking_env_cfg import ObsGroup, ObsTerm
import whole_body_tracking.tasks.tracking.mdp as mdp
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise


@configclass
class StudentPolicyCfg(ObsGroup):
    """学生策略观测配置"""

    # 运动命令
    command = ObsTerm(
        func=mdp.generated_commands,
        params={"command_name": "motion"}
    )

    # 锚点方向
    motion_anchor_ori_b = ObsTerm(
        func=mdp.motion_anchor_ori_b,
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.05, n_max=0.05)
    )

    # base_ang_vel
    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel,
        noise=Unoise(n_min=-0.2, n_max=0.2)
    )

    # 关节状态
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        noise=Unoise(n_min=-0.01, n_max=0.01)
    )

    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        noise=Unoise(n_min=-0.5, n_max=0.5)
    )

    actions = ObsTerm(func=mdp.last_action)
    
    object_pos_b = ObsTerm(
        func=mdp.object_pos_b, 
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.02, n_max=0.02))


@configclass
class TeacherPolicyCfg(ObsGroup):
    """教师策略观测配置 - 包含所有特权信息"""

    # 与G1FlatEnvCfg中的PolicyCfg完全一致
    command = ObsTerm(
        func=mdp.generated_commands,
        params={"command_name": "motion"}
    )

    motion_anchor_pos_b = ObsTerm(
        func=mdp.motion_anchor_pos_b,
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.25, n_max=0.25)
    )

    motion_anchor_ori_b = ObsTerm(
        func=mdp.motion_anchor_ori_b,
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.05, n_max=0.05)
    )

    base_lin_vel = ObsTerm(
        func=mdp.base_lin_vel,
        noise=Unoise(n_min=-0.5, n_max=0.5)
    )

    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel,
        noise=Unoise(n_min=-0.2, n_max=0.2)
    )

    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        noise=Unoise(n_min=-0.01, n_max=0.01)
    )

    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        noise=Unoise(n_min=-0.5, n_max=0.5)
    )

    actions = ObsTerm(func=mdp.last_action)
    
    object_pos_b = ObsTerm(
        func=mdp.object_pos_b, 
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.02, n_max=0.02))
    
    left_hand_rel_object = ObsTerm(
        func=mdp.hand_pos_rel_object_b,
        params={"command_name": "motion", "hand_body_name": "left_wrist_yaw_link"},
        noise=Unoise(n_min=-0.02, n_max=0.02),
        ) 
    
    right_hand_rel_object = ObsTerm(
        func=mdp.hand_pos_rel_object_b,
        params={"command_name": "motion", "hand_body_name": "right_wrist_yaw_link"},
        noise=Unoise(n_min=-0.02, n_max=0.02),
        )
    
    object_ori_b = ObsTerm(
        func=mdp.object_ori_b, 
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.02, n_max=0.02))
    
    object_lin_vel_b = ObsTerm(
        func=mdp.object_lin_vel_b, 
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.05, n_max=0.05))
    
    object_ang_vel_b = ObsTerm(
        func=mdp.object_ang_vel_b, 
        params={"command_name": "motion"},
        noise=Unoise(n_min=-0.1, n_max=0.1))


@configclass
class G1StudentDistillEnvCfg(G1FlatEnvCfg):
    """学生蒸馏环境配置"""

    def __post_init__(self):
        super().__post_init__()

        # 配置学生和教师观测组
        self.observations.student = StudentPolicyCfg()
        self.observations.teacher = TeacherPolicyCfg()

        # 默认策略使用学生观测
        self.observations.policy = self.observations.student

