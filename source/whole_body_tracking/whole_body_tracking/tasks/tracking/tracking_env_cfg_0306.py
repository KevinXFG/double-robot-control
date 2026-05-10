from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.assets import RigidObjectCfg   # 顶部 import 加这个

##
# Pre-defined configs
##
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import whole_body_tracking.tasks.tracking.mdp as mdp

##
# Scene definition
##

VELOCITY_RANGE = {
    "x": (-0.12, 0.12),
    "y": (-0.08, 0.08),
    "z": (-0.05, 0.05),
    "roll": (-0.12, 0.12),
    "pitch": (-0.12, 0.12),
    "yaw": (-0.20, 0.20),
}


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.84, 0.84, 0.84), opacity=1.0),
    )
    # robots
    robot: ArticulationCfg = MISSING
    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(1.0, 0.97, 0.92), intensity=2600.0)  # warm key light,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.90, 0.93, 1.00), intensity=450.0)  # soft ambient + nicer background,
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    )
    
    # ---- NEW: largebox primitive rigid body ----
    box = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Box",
    spawn=sim_utils.CuboidCfg(
        size=(0.3, 0.3, 0.3),

        # ✅ 你的版本：rigid_props 不要写 mass
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=False,
            disable_gravity=False,
            # 🔴 关键点1：提高最大解穿透速度
            # 你的代码里是 0.2，太小了，导致物理引擎“懒得”把手推出来
            max_depenetration_velocity=5.0,
        ),

        # ✅ 质量在 mass_props 里
        mass_props=sim_utils.MassPropertiesCfg(mass=2.0),

        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.3,
            dynamic_friction=1.15,
            restitution=0.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="min",
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            # 🔴 关键点2：调整接触偏移量
            # contact_offset 越大，物理引擎越早开始计算碰撞力
            contact_offset=0.01,
            rest_offset=0.0,
            collision_enabled=True,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.84, 0.78, 0.68),
            opacity=1.0,
        ),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.8, 0.0, 0.3 * 0.5),
        rot=(1.0, 0.0, 0.0, 0.0),
        lin_vel=(0, 0, 0),
        ang_vel=(0, 0, 0),
    ),
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandWithObjectCfg(
    asset_name="robot",
    object_asset_name="box",
    track_object=True,

    resampling_time_range=(1e9, 1e9),
    debug_vis=True,

    pose_range={
        "x": (-0.02, 0.02),
        "y": (-0.02, 0.02),
        "z": (-0.00, 0.00),   # 推箱子先别随机 z，防悬空
        "roll": (-0.0, 0.0),
        "pitch": (-0.0, 0.0),
        "yaw": (-0.05, 0.05),
    },
    velocity_range=VELOCITY_RANGE,
    joint_position_range=(-0.02, 0.02),
)


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.2, n_max=0.2)
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)
        object_pos_b = ObsTerm(func=mdp.object_pos_b, params={"command_name": "motion"},
                            noise=Unoise(n_min=-0.02, n_max=0.02))
        # ✅ 左右手相对箱子的位置（模仿 DreamControl 里的 rel_pose_object + hand_pose）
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
        object_ori_b = ObsTerm(func=mdp.object_ori_b, params={"command_name": "motion"},
                            noise=Unoise(n_min=-0.02, n_max=0.02))
        object_lin_vel_b = ObsTerm(func=mdp.object_lin_vel_b, params={"command_name": "motion"},
                            noise=Unoise(n_min=-0.05, n_max=0.05))
        object_ang_vel_b = ObsTerm(func=mdp.object_ang_vel_b, params={"command_name": "motion"},
                            noise=Unoise(n_min=-0.1, n_max=0.1))
        
        

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        object_pos_b = ObsTerm(func=mdp.object_pos_b, params={"command_name": "motion"})

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.9, 1.15),
            "dynamic_friction_range": (0.75, 1.0),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 16,
        },
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.015, 0.015), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )

    # interval
    # NOTE: disabled for the stability-first stage of single-robot box lifting.
    # push_robot = EventTerm(
    #     func=mdp.push_by_setting_velocity,
    #     mode="interval",
    #     interval_range_s=(1.0, 3.0),
    #     params={"velocity_range": VELOCITY_RANGE},
    # )
    
    # reset_box = EventTerm(
    #     func=mdp.reset_box_from_command,
    #     mode="reset",
    #     params={
    #         "asset_cfg": SceneEntityCfg("box"),
    #         "command_name": "motion",
    #     },
    # )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )

    # ---- stability / smoothness ----
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.2)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.3,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )
    # support_anchor_midfoot = RewTerm(
    #     func=mdp.anchor_xy_to_midfoot_exp,
    #     weight=1.5,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot"),
    #         "command_name": "motion",
    #         "left_foot_name": "left_ankle_roll_link",
    #         "right_foot_name": "right_ankle_roll_link",
    #         "std": 0.10,
    #     },
    # )
    # torso_tilt_l2 = RewTerm(
    #     func=mdp.body_pitch_roll_l2,
    #     weight=-0.4,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot"),
    #         "body_name": "torso_link",
    #     },
    # )
    # motion_support_feet_pos = RewTerm(
    #     func=mdp.motion_relative_body_position_error_exp,
    #     weight=1.2,
    #     params={
    #         "command_name": "motion",
    #         "std": 0.12,
    #         "body_names": ["left_ankle_roll_link", "right_ankle_roll_link"],
    #     },
    # )
    # motion_support_torso_ori = RewTerm(
    #     func=mdp.motion_relative_body_orientation_error_exp,
    #     weight=0.8,
    #     params={
    #         "command_name": "motion",
    #         "std": 0.20,
    #         "body_names": ["torso_link"],
    #     },
    # )

    # ---- box / grasp tracking ----
    motion_object_pos = RewTerm(
        func=mdp.motion_object_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.25},
    )
    motion_object_ori = RewTerm(
        func=mdp.motion_object_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.5},
    )
    motion_object_lin_vel = RewTerm(
        func=mdp.motion_object_linear_velocity_error_exp,
        weight=0.6,
        params={"command_name": "motion", "std": 0.8},
    )
    motion_object_ang_vel = RewTerm(
        func=mdp.motion_object_angular_velocity_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 1.6},
    )
    object_ang_vel_damp = RewTerm(
        func=mdp.object_ang_vel_l2,
        weight=-0.08,
        params={"asset_cfg": SceneEntityCfg("box")},
    )
    motion_hand_box_left = RewTerm(
        func=mdp.motion_hand_object_relative_position_error_exp,
        weight=1.2,
        params={
            "command_name": "motion",
            "std": 0.12,
            "body_names": ["left_wrist_yaw_link"],
        },
    )
    motion_hand_box_right = RewTerm(
        func=mdp.motion_hand_object_relative_position_error_exp,
        weight=1.2,
        params={
            "command_name": "motion",
            "std": 0.12,
            "body_names": ["right_wrist_yaw_link"],
        },
    )
    object_height = RewTerm(
        func=mdp.object_height_above_threshold,
        weight=1.2,
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "height_thres": 0.84,
            "fall_thres": 0.5,
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "left_ankle_roll_link",
                "right_ankle_roll_link",
                "left_wrist_yaw_link",
                "right_wrist_yaw_link",
            ],
        },
    )
    # object_drop = DoneTerm(
    #     func=mdp.object_drop_relative_to_ref,
    #     params={
    #         "asset_cfg": SceneEntityCfg("box"),
    #         "command_name": "motion",
    #         "raised_thres": 0.4,
    #         "drop_margin": 0.2,
    #     },
    # )
    # hand_box_grasp_lost = DoneTerm(
    #     func=mdp.hand_object_rel_pos_error_gt_when_lifted,
    #     params={
    #         "command_name": "motion",
    #         "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"],
    #         "raised_thres": 0.24,
    #         "err_thres": 0.14,
    #     },
    # )
    # support_center_bad = DoneTerm(
    #     func=mdp.anchor_xy_far_from_midfoot,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot"),
    #         "command_name": "motion",
    #         "left_foot_name": "left_ankle_roll_link",
    #         "right_foot_name": "right_ankle_roll_link",
    #         "threshold": 0.16,
    #         "raised_thres": 0.22,
    #     },
    # )
    # torso_tilt_bad = DoneTerm(
    #     func=mdp.body_pitch_roll_too_large_when_lifted,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot"),
    #         "command_name": "motion",
    #         "body_name": "torso_link",
    #         "raised_thres": 0.22,
    #         "pitch_threshold": 0.55,
    #         "roll_threshold": 0.45,
    #     },
    # )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    pass


##
# Environment configuration
##


@configclass
class TrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 10.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "box"
        self.viewer.eye = (2.9, -2.4, 0.95)  # lower 3/4 view: include legs
        # (optional; only if your IsaacLab version exposes these fields)
        if hasattr(self.viewer, "env_index"):
            self.viewer.env_index = 0
        if hasattr(self.viewer, "lookat"):
            self.viewer.lookat = (0.0, 0.0, 0.40)
        elif hasattr(self.viewer, "target"):
            self.viewer.target = (0.0, 0.0, 0.40)

        
        # viewer settings
        # self.viewer.eye = (1.5, 1.5, 1.5)
        # self.viewer.origin_type = "asset_root"
        # self.viewer.asset_name = "robot"
