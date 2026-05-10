# Auto-generated merge file for dual-object carrying tasks.
# Put this file under: whole_body_tracking/tasks/tracking/
# The common MDP files are shared: commands_dual_twostage.py, observations_dual_twostage.py, rewards.py, terminations.py, events_dual.py.

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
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

from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import whole_body_tracking.tasks.tracking.mdp as mdp
from whole_body_tracking.tasks.tracking.mdp import commands_dual_twostage as mdp_cmd
from whole_body_tracking.tasks.tracking.mdp import observations_dual_twostage as obs_mdp
from whole_body_tracking.tasks.tracking.mdp import rewards as rew_mdp
from whole_body_tracking.tasks.tracking.mdp import terminations as term_mdp

# --------------------------------------------------------------------------------------
# Dual-robot tracking env cfg (two articulations + duplicated command/obs/reward/termination)
# --------------------------------------------------------------------------------------

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

# VELOCITY_RANGE = {
#     "x": (-0.0, 0.0),
#     "y": (-0.0, 0.0),
#     "z": (-0.0, 0.0),
#     "roll": (-0.0, 0.0),
#     "pitch": (-0.0, 0.0),
#     "yaw": (-0.0, 0.0),
# }


@configclass
class BoxDualSceneCfg(InteractiveSceneCfg):
    """Terrain scene with two legged robots."""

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

    # two robots
    robot: ArticulationCfg = MISSING
    robot2: ArticulationCfg = MISSING
    
    table = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    init_state=AssetBaseCfg.InitialStateCfg(
        # 按新数据第0帧箱子中心 (-0.3205, 0.3692) 往下对桌子
        # 这里沿用你原来桌子root相对箱子中心的大致偏移：(-0.25, +0.25)
        pos=(-0.8, 0.5, 0.0),
        rot=(0.70710678, 0.70710678, 0.0, 0.0),
    ),
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/user/ccl/yqz/xunliancanshu/whole_body_tracking/assets6/rtable.usd",
        scale=(0.001, 0.001, 0.001),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            ),
        ),
    )

    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.84, 0.52, 0.37),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                max_depenetration_velocity=2.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=3.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=0.9,
                restitution=0.0,
                friction_combine_mode="multiply",
                restitution_combine_mode="min",
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.01,
                rest_offset=0.0,
                collision_enabled=True,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.78, 0.62, 0.42),
                opacity=1.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(-0.3205, 0.3692, 0.9022),
            rot=(0.7490, 0.0100, 0.0113, -0.6624),
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
        ),
    )

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(1.0, 0.97, 0.92), intensity=5000.0)  # warm key light,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.70, 0.78, 0.90), intensity=800.0)  # soft ambient + nicer background,
    )

    # two contact sensors (one per robot)
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    )
    contact_forces2 = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot2/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=False
    )

# -------------------------
# MDP: commands / actions
# -------------------------


@configclass
class BoxDualScenePretrainCfg(InteractiveSceneCfg):
    """Stage-1 pretraining scene: two robots only, without box/table."""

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

    robot: ArticulationCfg = MISSING
    robot2: ArticulationCfg = MISSING

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(1.0, 0.97, 0.92), intensity=5000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.70, 0.78, 0.90), intensity=800.0),
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    )
    contact_forces2 = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot2/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=False
    )

@configclass
class BoxCommandsDualCfg:
    """Two motion commands (one per robot)."""

    motion = mdp_cmd.MotionCommandWithObjectCfg(
    asset_name="robot",
    object_asset_name="box",
    track_object=True,

    # 让 leader 在 reset 时摆桌子
    table_asset_name=None,
    place_table_on_reset=False,

    # 先不加 XY 偏移，先让桌子中心对到箱子中心下面
    table_xy_offset=(0.0, 0.0),

    # 注意：这是桌子根节点高度，不是桌面高度
    # 先给一个初值，后面根据第0帧效果微调
    table_root_z=0.0,

    # 先保持你现在桌子的朝向
    table_quat_w=(0.70710678, -0.70710678, 0.0, 0.0),

    resampling_time_range=(1.0e9, 1.0e9),
    debug_vis=True,
    pose_range={
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.0, 0.0),
        "roll": (0.0, 0.0),
        "pitch": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    },
    velocity_range=VELOCITY_RANGE,
    joint_position_range=(-0.03, 0.03),

    prefer_ground_centered_start=False,
    preferred_start_step=0,
    z_tol=0.03,
    xy_tol=0.12,
)

    # NOTE: motion2 follows motion's time_steps + root randomization (sync_with="motion")
    motion2 = mdp_cmd.MotionCommandWithObjectCfg(
        asset_name="robot2",
        object_asset_name="box",
        track_object=True,
        # 只让 leader 在 reset 时摆桌子，避免两个 command 重复写同一张桌子。
        place_table_on_reset=False,
        sync_with="motion",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        pose_range={
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.03, 0.03),
        # Start from a frame where the box is on the ground and centered between the pair.
        prefer_ground_centered_start=False,
        preferred_start_step=0,
        z_tol=0.03,
        xy_tol=0.12,
    )



@configclass
class BoxCommandsDualPretrainCfg:
    """Stage-1 commands: keep virtual object slots in observations, but do not spawn/track a real box."""

    motion = mdp_cmd.MotionCommandWithObjectCfg(
        asset_name="robot",
        object_asset_name="box",
        track_object=False,
        table_asset_name=None,
        place_table_on_reset=False,
        table_xy_offset=(0.0, 0.0),
        table_root_z=0.0,
        table_quat_w=(1.0, 0.0, 0.0, 0.0),
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        prefer_ground_centered_start=False,
        preferred_start_step=0,
        z_tol=0.03,
        xy_tol=0.12,
    )

    motion2 = mdp_cmd.MotionCommandWithObjectCfg(
        asset_name="robot2",
        object_asset_name="box",
        track_object=False,
        place_table_on_reset=False,
        sync_with="motion",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        pose_range={
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        prefer_ground_centered_start=False,
        preferred_start_step=0,
        z_tol=0.03,
        xy_tol=0.12,
    )

@configclass
class ActionsDualCfg:
    """Two joint position action terms (one per robot)."""
    #现在是把所有的观测都塞给actor了

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)
    joint_pos2 = mdp.JointPositionActionCfg(asset_name="robot2", joint_names=[".*"], use_default_offset=True)


# -------------------------
# MDP: observations
# -------------------------

@configclass
class ObservationsDualCfg:
    """Observations for two robots."""

    @configclass
    class PolicyCfg(ObsGroup):
        # --- robot1 ---
        command1 = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion1_anchor_pos_b = ObsTerm(
            func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        motion1_anchor_ori_b = ObsTerm(
            func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base1_lin_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base1_ang_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint1_pos = ObsTerm(
            func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint1_vel = ObsTerm(
            func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )


        # --- object (robot1 base frame) ---
        obj_pos1_b = ObsTerm(func=obs_mdp.object_pos_b, params={"command_name": "motion"})
        obj_ori1_b = ObsTerm(func=obs_mdp.object_ori_b, params={"command_name": "motion"})
        obj_lin_vel1_b = ObsTerm(func=obs_mdp.object_lin_vel_b, params={"command_name": "motion"})
        obj_ang_vel1_b = ObsTerm(func=obs_mdp.object_ang_vel_b, params={"command_name": "motion"})
        hand1_left_rel_obj_b = ObsTerm(
            func=obs_mdp.hand_pos_rel_object_b, params={"command_name": "motion", "hand_body_name": "left_wrist_yaw_link"}
        )
        hand1_right_rel_obj_b = ObsTerm(
            func=obs_mdp.hand_pos_rel_object_b, params={"command_name": "motion", "hand_body_name": "right_wrist_yaw_link"}
        )

        # --- robot2 ---
        command2 = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion2"})
        motion2_anchor_pos_b = ObsTerm(
            func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        motion2_anchor_ori_b = ObsTerm(
            func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base2_lin_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.05, n_max=0.30)
        )
        base2_ang_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint2_pos = ObsTerm(
            func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint2_vel = ObsTerm(
            func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )


        # --- object (robot2 base frame) ---
        obj_pos2_b = ObsTerm(func=obs_mdp.object_pos_b, params={"command_name": "motion2"})
        obj_ori2_b = ObsTerm(func=obs_mdp.object_ori_b, params={"command_name": "motion2"})
        obj_lin_vel2_b = ObsTerm(func=obs_mdp.object_lin_vel_b, params={"command_name": "motion2"})
        obj_ang_vel2_b = ObsTerm(func=obs_mdp.object_ang_vel_b, params={"command_name": "motion2"})
        hand2_left_rel_obj_b = ObsTerm(
            func=obs_mdp.hand_pos_rel_object_b, params={"command_name": "motion2", "hand_body_name": "left_wrist_yaw_link"}
        )
        hand2_right_rel_obj_b = ObsTerm(
            func=obs_mdp.hand_pos_rel_object_b, params={"command_name": "motion2", "hand_body_name": "right_wrist_yaw_link"}
        )


        # --- coordination (robot2 in robot1 yaw frame) ---
        pair_rel_xy_b = ObsTerm(func=obs_mdp.pair_rel_pos_xy_b)

        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        # robot1
        command1 = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion1_anchor_pos_b = ObsTerm(func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion1_anchor_ori_b = ObsTerm(func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body1_pos = ObsTerm(func=obs_mdp.robot_body_pos_b, params={"command_name": "motion"})
        body1_ori = ObsTerm(func=obs_mdp.robot_body_ori_b, params={"command_name": "motion"})
        base1_lin_vel_w = ObsTerm(func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion"})
        base1_ang_vel_w = ObsTerm(func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion"})
        joint1_pos = ObsTerm(func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion"})
        joint1_vel = ObsTerm(func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion"})


        # object (robot1 base frame)
        obj_pos1_b = ObsTerm(func=obs_mdp.object_pos_b, params={"command_name": "motion"})
        obj_ori1_b = ObsTerm(func=obs_mdp.object_ori_b, params={"command_name": "motion"})
        obj_lin_vel1_b = ObsTerm(func=obs_mdp.object_lin_vel_b, params={"command_name": "motion"})
        obj_ang_vel1_b = ObsTerm(func=obs_mdp.object_ang_vel_b, params={"command_name": "motion"})
        hand1_left_rel_obj_b = ObsTerm(
            func=obs_mdp.hand_pos_rel_object_b, params={"command_name": "motion", "hand_body_name": "left_wrist_yaw_link"}
        )
        hand1_right_rel_obj_b = ObsTerm(
            func=obs_mdp.hand_pos_rel_object_b, params={"command_name": "motion", "hand_body_name": "right_wrist_yaw_link"}
        )

        # robot2
        command2 = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion2"})
        motion2_anchor_pos_b = ObsTerm(func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion2"})
        motion2_anchor_ori_b = ObsTerm(func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion2"})
        body2_pos = ObsTerm(func=obs_mdp.robot_body_pos_b, params={"command_name": "motion2"})
        body2_ori = ObsTerm(func=obs_mdp.robot_body_ori_b, params={"command_name": "motion2"})
        base2_lin_vel_w = ObsTerm(func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion2"})
        base2_ang_vel_w = ObsTerm(func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion2"})
        joint2_pos = ObsTerm(func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion2"})
        joint2_vel = ObsTerm(func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion2"})

        # --- coordination (robot2 in robot1 yaw frame) ---
        pair_rel_xy_b = ObsTerm(func=obs_mdp.pair_rel_pos_xy_b)

        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


# -------------------------
# MDP: events
# -------------------------

@configclass
class EventDualCfg:
    """Startup randomizations duplicated for both robots."""

    # physics_material = EventTerm(
    #     func=mdp.randomize_rigid_body_material,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
    #         "static_friction_range": (0.3, 1.6),
    #         "dynamic_friction_range": (0.3, 1.2),
    #         "restitution_range": (0.0, 0.5),
    #         "num_buckets": 64,
    #     },
    # )
    # physics_material2 = EventTerm(
    #     func=mdp.randomize_rigid_body_material,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot2", body_names=".*"),
    #         "static_friction_range": (0.3, 1.6),
    #         "dynamic_friction_range": (0.3, 1.2),
    #         "restitution_range": (0.0, 0.5),
    #         "num_buckets": 64,
    #     },
    # )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.0001, 0.0001),
            "operation": "add",
        },
    )
    add_joint_default_pos2 = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot2", joint_names=[".*"]),
            "pos_distribution_params": (-0.0001, 0.0001),
            "operation": "add",
        },
    )

    # base_com = EventTerm(
    #     func=mdp.randomize_rigid_body_com,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
    #         "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
    #     },
    # )
    # base_com2 = EventTerm(
    #     func=mdp.randomize_rigid_body_com,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot2", body_names="torso_link"),
    #         "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
    #     },
    # )

    #interval push (keep only robot1 for now; add robot2 if your mdp.push_by_setting_velocity supports asset_cfg)
    # push_robot = EventTerm(
    #     func=mdp.push_by_setting_velocity,
    #     mode="interval",
    #     interval_range_s=(1.0, 3.0),
    #     params={"velocity_range": VELOCITY_RANGE},
    # )


# -------------------------
# MDP: rewards
# -------------------------

@configclass
class BoxRewardsDualCfg:
    """Three-stage training on top of the original two-stage setup.

    Stage A: table contact formation + lift off table
    Stage B: stable carry in the air
    Stage C: controlled lowering to floor + release / stand-up
    """

    # Dataset-aligned phase boundaries for track*_new.npz
    # A:   0   -> 185
    # B: 186   -> 512
    # C1: 513  -> 572  (lowering)
    # C2: 573  -> end  (object frozen on floor, robot keeps adjusting)

    # -------------------------------
    # body imitation (kept from the 2-stage version)
    # -------------------------------
    motion1_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.4,
        params={"command_name": "motion", "std": 0.3},
    )
    motion1_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.4,
        params={"command_name": "motion", "std": 0.4},
    )
    motion1_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=0.9,
        params={"command_name": "motion", "std": 0.3},
    )
    motion1_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.9,
        params={"command_name": "motion", "std": 0.4},
    )
    motion1_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=0.6,
        params={"command_name": "motion", "std": 1.0},
    )
    motion1_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=0.6,
        params={"command_name": "motion", "std": 3.14},
    )

    motion2_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.4,
        params={"command_name": "motion2", "std": 0.3},
    )
    motion2_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.4,
        params={"command_name": "motion2", "std": 0.4},
    )
    motion2_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=0.9,
        params={"command_name": "motion2", "std": 0.3},
    )
    motion2_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.9,
        params={"command_name": "motion2", "std": 0.4},
    )
    motion2_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=0.6,
        params={"command_name": "motion2", "std": 1.0},
    )
    motion2_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=0.6,
        params={"command_name": "motion2", "std": 3.14},
    )

    # -------------------------------
    # pair formation (all phases)
    # -------------------------------
    pair_keep_rel_xy = RewTerm(
        func=rew_mdp.pair_relative_xy_to_ref_exp,
        weight=0.28,
        params={"command_name_1": "motion", "command_name_2": "motion2", "std": 0.18},
    )

    # -------------------------------
    # Stage A: grasp + leave table
    # -------------------------------
    pair_grasp_q_A = RewTerm(
        func=rew_mdp.windowed_pair_grasp_quality_min_complex,
        weight=4.0,
        params=dict(
            command_name_1="motion",
            command_name_2="motion2",
            body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
            box_dims=(0.92, 0.40, 0.37),
            between_axis=1,
            long_axis=0,
            up_axis=2,
            end_margin=0.12,
            std_face=0.16,
            std_end=0.16,
            z_band=0.18,
            std_z=0.18,
            std_same_face=0.20,
            inside_margin=0.015,
            std_inside=0.12,
            auto_face_sign=True,
            hand_offset_local=(0.05, 0.0, 0.0),
            start_step=0,
            end_step=80,
        ),
    )

    table_clearance_A = RewTerm(
        func=rew_mdp.windowed_table_clearance_reward,
        weight=1.5,
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "table_top_z": 0.74,
            "box_dims": (0.92, 0.40, 0.37),
            "target_clearance": 0.03,
            "command_name": "motion",
            "start_step": 0,
            "end_step": 80,
        },
    )

    # -------------------------------
    # Stage B: carry in the air
    # 目标：别只是“箱子在空中”，而是“手托着箱子在搬”
    # -------------------------------
    pair_grasp_q_B = RewTerm(
        func=rew_mdp.windowed_pair_grasp_quality_min_complex,
        weight=3.0,
        params=dict(
            command_name_1="motion",
            command_name_2="motion2",
            body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
            box_dims=(0.92, 0.40, 0.37),
            between_axis=1,
            long_axis=0,
            up_axis=2,
            end_margin=0.12,
            std_face=0.16,
            std_end=0.16,
            z_band=0.18,
            std_z=0.18,
            std_same_face=0.20,
            inside_margin=0.015,
            std_inside=0.12,
            auto_face_sign=True,
            hand_offset_local=(0.05, 0.0, 0.0),
            start_step=80,
            end_step=297,
        ),
    )

    object_ref_z_B = RewTerm(
        func=rew_mdp.windowed_object_ref_z_reward,
        weight=1.2,
        params={
            "command_name": "motion",
            "std": 0.06,
            "start_step": 80,
            "end_step": 297,
        },
    )

    object_pos_B = RewTerm(
        func=rew_mdp.windowed_motion_object_position_error_exp,
        weight=0.45,
        params={
            "command_name": "motion",
            "std": 0.32,
            "start_step": 80,
            "end_step": 297,
        },
    )

    object_ori_B = RewTerm(
        func=rew_mdp.windowed_motion_object_orientation_error_exp,
        weight=0.15,
        params={
            "command_name": "motion",
            "std": 0.50,
            "start_step": 80,
            "end_step": 297,
        },
    )

    object_wobble_B = RewTerm(
        func=rew_mdp.windowed_object_wobble_penalty,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "command_name": "motion",
            "start_step": 80,
            "end_step": 297,
        },
    )

    hand_carry_B = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=0.8,
        params={
            "command_name": "motion",
            "std": 0.18,
            "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"],
            "palm_offset_local": (0.05, 0.0, 0.0),
            "start_step": 80,
            "end_step": 297,
        },
    )

    hand_carry_B_2 = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=0.8,
        params={
            "command_name": "motion2",
            "std": 0.18,
            "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"],
            "palm_offset_local": (0.05, 0.0, 0.0),
            "start_step": 80,
            "end_step": 297,
        },
    )

    # -------------------------------
    # Stage C1: lower to floor
    # 目标：平稳放下，不要太硬压到参考落点
    # -------------------------------
    object_pos_C1 = RewTerm(
        func=rew_mdp.windowed_motion_object_position_error_exp,
        weight=0.6,
        params={
            "command_name": "motion",
            "std": 0.24,
            "start_step": 297,
            "end_step": 357,
        },
    )

    place_to_floor_C1 = RewTerm(
        func=rew_mdp.windowed_place_to_floor_reward,
        weight=3.5,
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "box_dims": (0.92, 0.40, 0.37),
            "floor_z": 0.0,
            "target_offset": 0.00,
            "std": 0.06,
            "command_name": "motion",
            "start_step": 305,
            "end_step": 357,
        },
    )

    object_wobble_C1 = RewTerm(
        func=rew_mdp.windowed_object_wobble_penalty,
        weight=-0.06,
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "command_name": "motion",
            "start_step": 297,
            "end_step": 357,
        },
    )

    # -------------------------------
    # Stage C2: release / stand-up
    # 目标：箱子留在地上，手更明确退出
    # -------------------------------
    object_pos_C2 = RewTerm(
        func=rew_mdp.windowed_motion_object_position_error_exp,
        weight=0.5,
        params={
            "command_name": "motion",
            "std": 0.18,
            "start_step": 357,
            "end_step": None,
        },
    )

    object_ori_C2 = RewTerm(
        func=rew_mdp.windowed_motion_object_orientation_error_exp,
        weight=0.3,
        params={
            "command_name": "motion",
            "std": 0.30,
            "start_step": 357,
            "end_step": None,
        },
    )

    object_wobble_C2 = RewTerm(
        func=rew_mdp.windowed_object_wobble_penalty,
        weight=-0.12,
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "command_name": "motion",
            "start_step": 357,
            "end_step": None,
        },
    )

    hand_release_C2 = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=1.5,
        params={
            "command_name": "motion",
            "std": 0.18,
            "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"],
            "palm_offset_local": (0.05, 0.0, 0.0),
            "start_step": 357,
            "end_step": None,
        },
    )

    hand_release_C2_2 = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=1.5,
        params={
            "command_name": "motion2",
            "std": 0.18,
            "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"],
            "palm_offset_local": (0.05, 0.0, 0.0),
            "start_step": 357,
            "end_step": None,
        },
    )
    # -------------------------------
    # regularization
    # -------------------------------
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.03)


    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_limit2 = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot2", joint_names=[".*"])},
    )

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"],
            ),
            "threshold": 1.0,
        },
    )
    undesired_contacts2 = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces2",
                body_names=[r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"],
            ),
            "threshold": 1.0,
        },
    )
# -------------------------
# MDP: terminations
# -------------------------


@configclass
class BoxRewardsDualPretrainCfg:
    """Stage-1 pretrained rewards: keep dual-robot motion prior, remove box/table task shaping."""

    motion1_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion1_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion1_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion1_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion1_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion1_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )

    motion2_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion2", "std": 0.3},
    )
    motion2_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion2", "std": 0.4},
    )
    motion2_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion2", "std": 0.3},
    )
    motion2_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion2", "std": 0.4},
    )
    motion2_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion2", "std": 1.0},
    )
    motion2_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion2", "std": 3.14},
    )

    # pair_keep_rel_xy = RewTerm(
    #     func=rew_mdp.pair_relative_xy_to_ref_exp,
    #     weight=0.28,
    #     params={"command_name_1": "motion", "command_name_2": "motion2", "std": 0.18},
    # )
#0422修改 1e-1 -> 1e-2
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
#-10 -> -1
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_limit2 = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot2", joint_names=[".*"])},
    )
    
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"],
            ),
            "threshold": 1.0,
        },
    )
    undesired_contacts2 = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces2",
                body_names=[r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"],
            ),
            "threshold": 1.0,
        },
    )

@configclass
class TerminationsDualCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    clip_end = DoneTerm(func=term_mdp.motion_clip_end, params={"command_name": "motion"})

    # robot1
    anchor_pos = DoneTerm(func=mdp.bad_anchor_pos_z_only, params={"command_name": "motion", "threshold": 0.25})
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori, params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8}
    )
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "left_ankle_roll_link",   # 左脚踝
                "right_ankle_roll_link",  # 右脚踝
                "left_wrist_yaw_link",    # 左手腕
                "right_wrist_yaw_link",   # 右手腕
            ],
        },
    )

    # robot2
    anchor_pos2 = DoneTerm(func=mdp.bad_anchor_pos_z_only, params={"command_name": "motion2", "threshold": 0.25})
    anchor_ori2 = DoneTerm(
        func=mdp.bad_anchor_ori, params={"asset_cfg": SceneEntityCfg("robot2"), "command_name": "motion2", "threshold": 0.8}
    )
    ee_body_pos2 = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion2",
            "threshold": 0.25,
            "body_names": [
                "left_ankle_roll_link",   # 左脚踝
                "right_ankle_roll_link",  # 右脚踝
                "left_wrist_yaw_link",    # 左手腕
                "right_wrist_yaw_link",   # 右手腕
            ],
        },
    )
    
    # box_slip = DoneTerm(
    #     func=term_mdp.slip_when_lifted_by_pair_grasp,
    #     params=dict(
    #         asset_cfg=SceneEntityCfg("box"),
    #         command_name_1="motion",
    #         command_name_2="motion2",
    #         body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
    #         lifted_z=0.22,
    #         q_thres=0.18,
    #         warmup_steps=40,   # 建议先 40（更不严格）
    #         # grasp params (same as rewards)
    #         box_dims=(0.69, 0.35, 0.34),
    #         between_axis=1, long_axis=0, up_axis=2,
    #         end_margin=0.12,
    #         std_face=0.10, std_end=0.10,
    #         z_band=0.18, std_z=0.12,
    #         std_same_face=0.14,
    #         inside_margin=0.015, std_inside=0.08,
    #         auto_face_sign=True,
    #         hand_offset_local=(0.0, 0.0, 0.0),
    #         ),
    #     )

    # box_drop = DoneTerm(
    #     func=term_mdp.drop_event_when_falling_by_pair_grasp,
    #     params=dict(
    #         asset_cfg=SceneEntityCfg("box"),
    #         command_name_1="motion",
    #         command_name_2="motion2",
    #         body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
    #         drop_z=0.20,
    #         vz_thres=0.35,
    #         warmup_steps=40,
    #         use_ref_carry_phase=True,   # 只依赖 object track（通常比手可靠）
    #         ref_raised_thres=0.27,
    #         # same grasp params
    #         box_dims=(0.69, 0.35, 0.34),
    #         between_axis=1, long_axis=0, up_axis=2,
    #         end_margin=0.12,
    #         std_face=0.10, std_end=0.10,
    #         z_band=0.18, std_z=0.12,
    #         std_same_face=0.14,
    #         inside_margin=0.015, std_inside=0.08,
    #         auto_face_sign=True,
    #         hand_offset_local=(0.0, 0.0, 0.0),
    #         ),
    #     )

    # --- box cooperation failures ---
    # If the reference has lifted the box, but the simulated box drops far below the reference -> terminate.
    # object_drop = DoneTerm(
    # func=term_mdp.object_drop_relative_to_ref,
    # params={
    #     "asset_cfg": SceneEntityCfg("box"),
    #     "command_name": "motion",
    #     "raised_thres": 0.35,
    #     "drop_margin": 0.25,
    #     },
    # )
    # # During lift phase, if either robot loses the reference grasp relative to the box -> terminate.
    # grasp1_lost = DoneTerm(
    #     func=term_mdp.hand_object_rel_pos_error_gt_when_lifted,
    #     params={"command_name": "motion", "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"], "raised_thres": 0.45, "err_thres": 0.25},
    # )
    # grasp2_lost = DoneTerm(
    #     func=term_mdp.hand_object_rel_pos_error_gt_when_lifted,
    #     params={"command_name": "motion2", "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"], "raised_thres": 0.45, "err_thres": 0.25},
    # )



@configclass
class CurriculumDualCfg:
    pass


# -------------------------
# Environment configuration
# -------------------------

@configclass
class BoxTrackingDualEnvCfg(ManagerBasedRLEnvCfg):
    """Two-robot imitation tracking env."""

    scene: BoxDualSceneCfg = BoxDualSceneCfg(num_envs=4096, env_spacing=2.5)

    observations: ObservationsDualCfg = ObservationsDualCfg()
    actions: ActionsDualCfg = ActionsDualCfg()
    commands: BoxCommandsDualCfg = BoxCommandsDualCfg()

    rewards: BoxRewardsDualCfg = BoxRewardsDualCfg()
    terminations: TerminationsDualCfg = TerminationsDualCfg()
    events: EventDualCfg = EventDualCfg()
    curriculum: CurriculumDualCfg = CurriculumDualCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 15.5  # ~10.83 s clip @ 59 fps, keep a small margin

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # viewer settings (cinematic 3/4 view)
        # Tip: set origin to the interaction center (box) so both robots stay in frame.
        # self.viewer.origin_type = "asset_root"
        # self.viewer.asset_name = "box"
        # self.viewer.eye = (2.9, -2.4, 0.95)  # lower 3/4 view: include legs
        # (optional; only if your IsaacLab version exposes these fields)
        if hasattr(self.viewer, "env_index"):
            self.viewer.env_index = 0
        if hasattr(self.viewer, "lookat"):
            self.viewer.lookat = (0.0, 0.0, 0.40)
        elif hasattr(self.viewer, "target"):
            self.viewer.target = (0.0, 0.0, 0.40)

        # self.viewer.eye = (1.5, 1.5, 1.5)
        # self.viewer.origin_type = "asset_root"
        # self.viewer.asset_name = "robot"

@configclass
class BoxTrackingDualPretrainEnvCfg(ManagerBasedRLEnvCfg):
    """Stage-1 no-box pretraining env with the same observation dimensions as the box stage."""

    scene: BoxDualScenePretrainCfg = BoxDualScenePretrainCfg(num_envs=4096, env_spacing=2.5)

    observations: ObservationsDualCfg = ObservationsDualCfg()
    actions: ActionsDualCfg = ActionsDualCfg()
    commands: BoxCommandsDualPretrainCfg = BoxCommandsDualPretrainCfg()

    rewards: BoxRewardsDualPretrainCfg = BoxRewardsDualPretrainCfg()
    terminations: TerminationsDualCfg = TerminationsDualCfg()
    events: EventDualCfg = EventDualCfg()
    curriculum: CurriculumDualCfg = CurriculumDualCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 15.5

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        if hasattr(self.viewer, "env_index"):
            self.viewer.env_index = 0
        if hasattr(self.viewer, "lookat"):
            self.viewer.lookat = (0.0, 0.0, 0.40)
        elif hasattr(self.viewer, "target"):
            self.viewer.target = (0.0, 0.0, 0.40)
