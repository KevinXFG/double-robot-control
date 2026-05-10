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
from whole_body_tracking.tasks.tracking.mdp import commands_dual as mdp_cmd
from whole_body_tracking.tasks.tracking.mdp import observations_dual as obs_mdp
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


@configclass
class MyDualSceneCfg(InteractiveSceneCfg):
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
    
    table = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/yqz/whole_body_tracking/assets3/table.usd",
        scale=(0.001, 0.001, 0.001),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=True,
            disable_gravity=True,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
        ),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.5, 0.0),
        rot=(0.70710678, 0.70710678, 0.0, 0.0),  # 先保留你当前这个
        lin_vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
    ),
)
    
    # A box object placed between the two robots (for carry / tracking tasks).
    # NOTE: This only spawns the box. If you also want the box to follow the
    # reference motion, you must drive it from commands (see MotionCommandWithObject).
    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 0.44, 0.375),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.3,
                dynamic_friction=1.1,
                restitution=0.0,
                friction_combine_mode="multiply",
                restitution_combine_mode="min",
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.01,
                rest_offset=0.0,
                collision_enabled=True,
            ),
            #collision_group=-1,
            # Keep it fully visible by default.
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.78, 0.62, 0.42), opacity=1.0)  # cardboard-like,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            # robot1 at (0,0), robot2 at (0,1.0) in flat cfg -> mid is (0, 0.5).
            pos=(0.0, 0.0, 1.0),
            rot=(1.0, 0.0, 0.0, 0.0),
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
class CommandsDualCfg:
    """Two motion commands (one per robot)."""

    motion = mdp_cmd.MotionCommandWithObjectCfg(
        asset_name="robot",
        object_asset_name="box",
        track_object=True,
        # keep always-resample only on reset/end (effectively "never" by time)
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
        # Start from a frame where the box is on the ground and centered between the pair.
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
        # Start from a frame where the box is on the ground and centered between the pair.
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
            func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.15, n_max=0.15)
        )
        motion1_anchor_ori_b = ObsTerm(
            func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base1_lin_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion"}, noise=Unoise(n_min=-0.35, n_max=0.35)
        )
        base1_ang_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion"}, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        joint1_pos = ObsTerm(
            func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint1_vel = ObsTerm(
            func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion"}, noise=Unoise(n_min=-0.35, n_max=0.35)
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
            func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.15, n_max=0.15)
        )
        motion2_anchor_ori_b = ObsTerm(
            func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base2_lin_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.35, n_max=0.35)
        )
        base2_ang_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        joint2_pos = ObsTerm(
            func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint2_vel = ObsTerm(
            func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.5, n_max=0.5)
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

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    physics_material2 = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot2", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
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
    add_joint_default_pos2 = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot2", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    base_com2 = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot2", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # interval push (keep only robot1 for now; add robot2 if your mdp.push_by_setting_velocity supports asset_cfg)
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
class RewardsDualCfg:
    """Sum of two imitation rewards (scaled so total magnitude stays close to single-robot)."""

    # robot1 (weights /2)
    motion1_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.3}
    )
    motion1_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.4}
    )
    motion1_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.3}
    )
    motion1_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.4}
    )
    motion1_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 1.0}
    )
    motion1_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 3.14}
    )


    # --- object imitation (robot1) ---
    motion1_object_pos = RewTerm(
        func=mdp.motion_object_position_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.25}
    )
    motion1_object_ori = RewTerm(
        func=mdp.motion_object_orientation_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.5}
    )
    motion1_object_lin_vel = RewTerm(
        func=rew_mdp.motion_object_linear_velocity_error_exp, weight=0.5, params={"command_name": "motion", "std": 1.0}
    )
    motion1_object_ang_vel = RewTerm(
        func=rew_mdp.motion_object_angular_velocity_error_exp, weight=0.5, params={"command_name": "motion", "std": 2.5}
    )
    object_wobble = RewTerm(func=rew_mdp.object_ang_vel_l2, weight=-0.01, params={"asset_cfg": SceneEntityCfg("box")})
    motion1_hand_box_left = RewTerm(
        func=mdp.motion_hand_object_relative_position_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.1, "body_names": ["left_wrist_yaw_link"]},
    )
    motion1_hand_box_right = RewTerm(
        func=mdp.motion_hand_object_relative_position_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.1, "body_names": ["right_wrist_yaw_link"]},
    )

    # robot2 (weights /2)
    motion2_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp, weight=0.5, params={"command_name": "motion2", "std": 0.3}
    )
    motion2_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp, weight=0.5, params={"command_name": "motion2", "std": 0.4}
    )
    motion2_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp, weight=1.0, params={"command_name": "motion2", "std": 0.3}
    )
    motion2_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp, weight=1.0, params={"command_name": "motion2", "std": 0.4}
    )
    motion2_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp, weight=1.0, params={"command_name": "motion2", "std": 1.0}
    )
    motion2_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp, weight=1.0, params={"command_name": "motion2", "std": 3.14}
    )


    # --- object imitation (robot2) ---
    motion2_object_pos = RewTerm(
        func=mdp.motion_object_position_error_exp, weight=0.2, params={"command_name": "motion2", "std": 0.25}
    )
    motion2_object_ori = RewTerm(
        func=mdp.motion_object_orientation_error_exp, weight=0.3, params={"command_name": "motion2", "std": 0.5}
    )
    motion2_hand_box_left = RewTerm(
        func=mdp.motion_hand_object_relative_position_error_exp,
        weight=0.0,
        params={"command_name": "motion2", "std": 0.1, "body_names": ["left_wrist_yaw_link"]},
    )
    motion2_hand_box_right = RewTerm(
        func=mdp.motion_hand_object_relative_position_error_exp,
        weight=0.0,
        params={"command_name": "motion2", "std": 0.1, "body_names": ["right_wrist_yaw_link"]},
    )

    # shared regularization
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)

    # --- coordination rewards (keep the pair formation stable) ---
    pair_keep_rel_xy = RewTerm(
        func=rew_mdp.pair_relative_xy_to_ref_exp,
        weight=0.2,
        params={"command_name_1": "motion", "command_name_2": "motion2", "std": 0.18},
    )
    #pair_yaw_align = RewTerm(func=rew_mdp.pair_yaw_align_exp, weight=0.05, params={"std": 0.5})
    pair_base_vel_match = RewTerm(func=rew_mdp.pair_base_vel_match_exp, weight=0.02, params={"std": 0.6})

    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
    )
    joint_limit2 = RewTerm(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot2", joint_names=[".*"])}
    )

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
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
    undesired_contacts2 = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces2",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )
    
    lift_box_gated = RewTerm(
        func=rew_mdp.gated_lift_height_by_pair_grasp_complex,
        weight=0.5,  # 先强一点，目标是先抬起来
        params=dict(
            asset_cfg=SceneEntityCfg("box"),
            command_name_1="motion",
            command_name_2="motion2",
            body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
            height_thres=0.32,   # 第一阶段先低一点（先离地）
            fall_thres=0.17,
            alpha=0.0,
            q_min=0.0,
            # grasp_quality 的同款参数（保持一致）
            box_dims=(0.69, 0.425, 0.34),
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
        ),
    )   

    pair_grasp_q = RewTerm(
        func=rew_mdp.pair_grasp_quality_min_complex,
        weight=2.0,
        params=dict(
            command_name_1="motion",
            command_name_2="motion2",
            body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
            box_dims=(0.69, 0.425, 0.34),
            between_axis=1, long_axis=0, up_axis=2,
            end_margin=0.12,
            std_face=0.16, std_end=0.16,
            z_band=0.18, std_z=0.18,
            std_same_face=0.20,
            inside_margin=0.015, std_inside=0.12,
            auto_face_sign=True,
            hand_offset_local=(0.05, 0.0, 0.0),
        ),
    )
    
    lift_box_bootstrap = RewTerm(
        func=rew_mdp.object_height_above_threshold,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "height_thres": 0.32,
            "fall_thres": 0.17,
        },
    )
    
    

# -------------------------
# MDP: terminations
# -------------------------

@configclass
class TerminationsDualCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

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
            "body_names": ["left_ankle_roll_link", "right_ankle_roll_link"],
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
            "body_names": ["left_ankle_roll_link", "right_ankle_roll_link"],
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
class TrackingDualEnvCfg(ManagerBasedRLEnvCfg):
    """Two-robot imitation tracking env."""

    scene: MyDualSceneCfg = MyDualSceneCfg(num_envs=4096, env_spacing=2.5)

    observations: ObservationsDualCfg = ObservationsDualCfg()
    actions: ActionsDualCfg = ActionsDualCfg()
    commands: CommandsDualCfg = CommandsDualCfg()

    rewards: RewardsDualCfg = RewardsDualCfg()
    terminations: TerminationsDualCfg = TerminationsDualCfg()
    events: EventDualCfg = EventDualCfg()
    curriculum: CurriculumDualCfg = CurriculumDualCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 15.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # viewer settings (cinematic 3/4 view)
        # Tip: set origin to the interaction center (box) so both robots stay in frame.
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

        # self.viewer.eye = (1.5, 1.5, 1.5)
        # self.viewer.origin_type = "asset_root"
        # self.viewer.asset_name = "robot"