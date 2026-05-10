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

# VELOCITY_RANGE = {
#     "x": (-0.5, 0.5),
#     "y": (-0.5, 0.5),
#     "z": (-0.2, 0.2),
#     "roll": (-0.52, 0.52),
#     "pitch": (-0.52, 0.52),
#     "yaw": (-0.78, 0.78),
# }

VELOCITY_RANGE = {
    "x": (-0.0, 0.0),
    "y": (-0.0, 0.0),
    "z": (-0.0, 0.0),
    "roll": (-0.0, 0.0),
    "pitch": (-0.0, 0.0),
    "yaw": (-0.0, 0.0),
}
# --------------------------------------------------------------------------------------
# Table-carry clip metadata (from the uploaded rooted table npz files)
# --------------------------------------------------------------------------------------
TABLE_USD_PATH = "/home/user/ccl/yqz/xunliancanshu/whole_body_tracking/assets4/table_700.usd"

# The dataset object root is rooted on the support-contact corner/foot, not at the AABB center.
# Keep the simulated rigid object on that same rooted frame.
TABLE_ROOT_HEIGHT_ON_GROUND = 0.0

# Semantic tabletop grasp frame:
# root -> (tabletop top-center), taken from the uploaded rooted table dataset.
TABLE_GRASP_FRAME_OFFSET_LOCAL = (0.45, 0.75, -0.35)

# Use a thin slab around the tabletop edges for grasp shaping.
TABLE_GRASP_DIMS = (0.9, 0.7, 0.045)

# The uploaded USD is authored with a fixed local-frame tilt relative to the rooted-table dataset.
# Apply this once as a constant asset correction so the tabletop is upright in Isaac.
TABLE_ASSET_LOCAL_QUAT_OFFSET = (1.0, 0.0, 0.0, 0.0)

# Extra in-plane yaw is applied about the semantic tabletop center/grasp frame, not about the rooted CAD corner.
# This keeps the table visually centered between the robots after switching which table side faces the pair.
TABLE_ASSET_LOCAL_POS_OFFSET = (0.0, 0.0, 0.0)
LEFT_PALM_OFFSET_LOCAL = (0.09, 0.045, 0.0)
RIGHT_PALM_OFFSET_LOCAL = (0.09, -0.045, 0.0)
TRACK1_SUPPORT_FRAME_OFFSET_LOCAL = (0.50, 0.37, 0.20)  # track1(v4): 左手主支撑
TRACK2_SUPPORT_FRAME_OFFSET_LOCAL = (0.50, 0.43, 0.20)  # track2(v5): 右手主支撑
# Start from the first frame where the table is already between the two robots in the rooted clip.
PREFERRED_START_STEP = 0

# Stage boundaries from track*_with_table_v2.npz metadata:
# phase suggestion = [200, 234, 315, 345], total_frames=433 @ 30 fps.
PHASE_APPROACH_END = 160
PHASE_CARRY_END = 260
PHASE_PLACE_END = 320
CLIP_TOTAL_FRAMES = 373
CLIP_FPS = 30.0


@configclass
class TableDualSceneCfg(InteractiveSceneCfg):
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
    
    # Rooted table rigid object tracked by the motion clip.
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=TABLE_USD_PATH,
            scale=(1.0, 1.0, 1.0),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                max_depenetration_velocity=0.8,
            ),
            mass_props=sim_utils.MassPropertiesCfg(
                mass=6.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.005,
                rest_offset=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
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


@configclass
class TableDualScenePretrainCfg(InteractiveSceneCfg):
    """Stage-1 pretraining scene: two robots only, without a real table."""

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

# -------------------------
# MDP: commands / actions
# -------------------------

@configclass
class TableCommandsDualCfg:
    """Two motion commands (one per robot)."""

    motion = mdp_cmd.MotionCommandWithObjectCfg(
    asset_name="robot",
    object_asset_name="table",
    track_object=True,

    # 让 leader 在 reset 时摆桌子
    table_asset_name=None,
    place_table_on_reset=False,

    # 先不加 XY 偏移，先让桌子中心对到箱子中心下面
    table_xy_offset=(0.0, 0.0),
    table_root_z=0.0,
    table_quat_w=(1.0, 0.0, 0.0, 0.0),
    object_root_height_on_ground=TABLE_ROOT_HEIGHT_ON_GROUND,
    object_rot_offset_local=TABLE_ASSET_LOCAL_QUAT_OFFSET,
    object_pos_offset_local=TABLE_ASSET_LOCAL_POS_OFFSET,

    resampling_time_range=(1.0e9, 1.0e9),
    debug_vis=True,
    pose_range={
        "x": (-0.0, 0.0),
        "y": (-0.0, 0.0),
        "z": (-0.0, 0.0),
        "roll": (-0.0, 0.0),
        "pitch": (-0.0, 0.0),
        "yaw": (-0.0, 0.0),
    },
    velocity_range=VELOCITY_RANGE,
    joint_position_range=(-0.01, 0.01),

    prefer_ground_centered_start=False,
    preferred_start_step=PREFERRED_START_STEP,
    z_tol=0.03,
    xy_tol=0.12,
)

    # NOTE: motion2 follows motion's time_steps + root randomization (sync_with="motion")
    motion2 = mdp_cmd.MotionCommandWithObjectCfg(
        asset_name="robot2",
        object_asset_name="table",
        track_object=True,
        # 只让 leader 在 reset 时摆桌子，避免两个 command 重复写同一张桌子。
        place_table_on_reset=False,
        object_root_height_on_ground=TABLE_ROOT_HEIGHT_ON_GROUND,
        object_rot_offset_local=TABLE_ASSET_LOCAL_QUAT_OFFSET,
        object_pos_offset_local=TABLE_ASSET_LOCAL_POS_OFFSET,
        sync_with="motion",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        pose_range={
            "x": (-0.0, 0.0),
            "y": (-0.0, 0.0),
            "z": (-0.0, 0.0),
            "roll": (-0.0, 0.0),
            "pitch": (-0.0, 0.0),
            "yaw": (-0.0, 0.0),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.01, 0.01),
        # Start from the first rooted-table frame; the rooted object sits on the support plane.
        prefer_ground_centered_start=False,
        preferred_start_step=PREFERRED_START_STEP,
        z_tol=0.03,
        xy_tol=0.12,
    )



@configclass
class TableCommandsDualPretrainCfg:
    """Stage-1 commands: keep virtual table slots in observations, but do not spawn/track a real table."""

    motion = mdp_cmd.MotionCommandWithObjectCfg(
        asset_name="robot",
        object_asset_name="table",
        track_object=False,
        table_asset_name=None,
        place_table_on_reset=False,
        table_xy_offset=(0.0, 0.0),
        table_root_z=0.0,
        table_quat_w=(1.0, 0.0, 0.0, 0.0),
        object_root_height_on_ground=TABLE_ROOT_HEIGHT_ON_GROUND,
        object_rot_offset_local=TABLE_ASSET_LOCAL_QUAT_OFFSET,
        object_pos_offset_local=TABLE_ASSET_LOCAL_POS_OFFSET,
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
        joint_position_range=(-0.001, 0.001),
        prefer_ground_centered_start=False,
        preferred_start_step=PREFERRED_START_STEP,
        z_tol=0.03,
        xy_tol=0.12,
    )

    motion2 = mdp_cmd.MotionCommandWithObjectCfg(
        asset_name="robot2",
        object_asset_name="table",
        track_object=False,
        table_asset_name=None,
        place_table_on_reset=False,
        object_root_height_on_ground=TABLE_ROOT_HEIGHT_ON_GROUND,
        object_rot_offset_local=TABLE_ASSET_LOCAL_QUAT_OFFSET,
        object_pos_offset_local=TABLE_ASSET_LOCAL_POS_OFFSET,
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
        joint_position_range=(-0.001, 0.001),
        prefer_ground_centered_start=False,
        preferred_start_step=PREFERRED_START_STEP,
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
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion",
                "hand_body_name": "left_wrist_yaw_link",
                "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": LEFT_PALM_OFFSET_LOCAL,
            },
        )
        hand1_right_rel_obj_b = ObsTerm(
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion",
                "hand_body_name": "right_wrist_yaw_link",
                "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": RIGHT_PALM_OFFSET_LOCAL,
            },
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
            func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.05, n_max=0.05)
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
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion2",
                "hand_body_name": "left_wrist_yaw_link",
                "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": LEFT_PALM_OFFSET_LOCAL,
            },
        )
        hand2_right_rel_obj_b = ObsTerm(
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion2",
                "hand_body_name": "right_wrist_yaw_link",
                "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": RIGHT_PALM_OFFSET_LOCAL,
            },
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
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion",
                "hand_body_name": "left_wrist_yaw_link",
                "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": LEFT_PALM_OFFSET_LOCAL,
            },
        )
        hand1_right_rel_obj_b = ObsTerm(
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion",
                "hand_body_name": "right_wrist_yaw_link",
                "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": RIGHT_PALM_OFFSET_LOCAL,
            },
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
        hand2_left_rel_obj_b = ObsTerm(
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion2",
                "hand_body_name": "left_wrist_yaw_link",
                "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": LEFT_PALM_OFFSET_LOCAL,
            },
        )
        hand2_right_rel_obj_b = ObsTerm(
            func=obs_mdp.palm_point_rel_object_b,
            params={
                "command_name": "motion2",
                "hand_body_name": "right_wrist_yaw_link",
                "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
                "palm_offset_local": RIGHT_PALM_OFFSET_LOCAL,
            },
        )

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
class TableRewardsDualCfg:
    """Minimal stage-based rewards for dual-robot table carry.

    思路：
    - 全局只保留必要的 imitation
    - A 段只强调“手掌到桌板下面 + 抬离支撑面”
    - B 段只强调“继续托住 + 桌子别掉”
    - C 段只强调“放回地面”
    - 去掉容易互相打架的重复几何项
    """

    # ------------------------------------------------------------------
    # 1) core imitation
    # ------------------------------------------------------------------
    motion1_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.0,#0.5
        params={"command_name": "motion", "std": 0.30},
    )
    motion1_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.0,#0.5
        params={"command_name": "motion", "std": 0.40},
    )
    motion1_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=0.0,#1.0
        params={"command_name": "motion", "std": 0.30},
    )
    motion1_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.0,#1.0
        params={"command_name": "motion", "std": 0.40},
    )
    motion1_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=0.0,#0.4
        params={"command_name": "motion", "std": 1.00},
    )
    motion1_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=0.0,#0.3
        params={"command_name": "motion", "std": 3.14},
    )

    motion2_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.0,#0.5
        params={"command_name": "motion2", "std": 0.30},
    )
    motion2_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.0,#0.5
        params={"command_name": "motion2", "std": 0.40},
    )
    motion2_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=0.0,#1.0
        params={"command_name": "motion2", "std": 0.30},
    )
    motion2_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.0,#1.0
        params={"command_name": "motion2", "std": 0.40},
    )
    motion2_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=0.0,#0.4
        params={"command_name": "motion2", "std": 1.00},
    )
    motion2_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=0.0,#0.3
        params={"command_name": "motion2", "std": 3.14},
    )

    # ------------------------------------------------------------------
    # 2) very light coordination
    # ------------------------------------------------------------------
    pair_keep_rel_xy = RewTerm(
        func=rew_mdp.pair_relative_xy_to_ref_exp,
        weight=0.10,
        params={"command_name_1": "motion", "command_name_2": "motion2", "std": 0.20},
    )

    # ------------------------------------------------------------------
    # 3) Stage A: 主支撑手先到桌板下面，辅助手只做弱跟随
    # ------------------------------------------------------------------
    palm_under_1_A = RewTerm(
        func=rew_mdp.windowed_palm_under_tabletop_reward,
        weight=3.20,
        params={
            "command_name": "motion",
            "body_names": ["left_wrist_yaw_link"],   # track1: 左手主支撑
            "tabletop_dims": TABLE_GRASP_DIMS,
            "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
            "target_gap": 0.008,
            "std_z": 0.03,
            "xy_margin": 0.015,
            "std_xy": 0.06,
            "long_axis": 0,
            "short_axis": 1,
            "up_axis": 2,
            "start_step": 0,
            "end_step": PHASE_APPROACH_END,
        },
    )

    palm_under_2_A = RewTerm(
        func=rew_mdp.windowed_palm_under_tabletop_reward,
        weight=3.20,
        params={
            "command_name": "motion2",
            "body_names": ["right_wrist_yaw_link"],  # track2: 右手主支撑
            "tabletop_dims": TABLE_GRASP_DIMS,
            "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
            "target_gap": 0.008,
            "std_z": 0.03,
            "xy_margin": 0.015,
            "std_xy": 0.06,
            "long_axis": 0,
            "short_axis": 1,
            "up_axis": 2,
            "start_step": 0,
            "end_step": PHASE_APPROACH_END,
        },
    )

    # 辅助手不强求“在桌板正下方”，只要求别完全乱飞
    aux_hand_rel_1_A = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=0.35,
        params={
            "command_name": "motion",
            "body_names": ["right_wrist_yaw_link"],  # track1: 右手辅助
            "std": 0.14,
            "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
            "start_step": 0,
            "end_step": PHASE_APPROACH_END,
        },
    )
    aux_hand_rel_2_A = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=0.35,
        params={
            "command_name": "motion2",
            "body_names": ["left_wrist_yaw_link"],   # track2: 左手辅助
            "std": 0.14,
            "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
            "start_step": 0,
            "end_step": PHASE_APPROACH_END,
        },
    )

    table_clearance_A = RewTerm(
        func=rew_mdp.windowed_table_clearance_reward,
        weight=1.50,
        params={
            "asset_cfg": SceneEntityCfg("table"),
            "table_top_z": 0.0,
            "box_dims": TABLE_GRASP_DIMS,
            "target_clearance": 0.005,
            "object_bottom_offset": TABLE_ROOT_HEIGHT_ON_GROUND,
            "command_name": "motion",
            "start_step": max(PHASE_APPROACH_END - 80, 0),
            "end_step": PHASE_APPROACH_END,
        },
    )

    # ------------------------------------------------------------------
    # 4) Stage B: 主支撑手继续托住，辅助手维持靠近与稳定
    # ------------------------------------------------------------------
    palm_under_1_B = RewTerm(
        func=rew_mdp.windowed_palm_under_tabletop_reward,
        weight=2.00,
        params={
            "command_name": "motion",
            "body_names": ["left_wrist_yaw_link"],   # track1: 左手主支撑
            "tabletop_dims": TABLE_GRASP_DIMS,
            "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
            "target_gap": 0.01,
            "std_z": 0.03,
            "xy_margin": 0.015,
            "std_xy": 0.07,
            "long_axis": 0,
            "short_axis": 1,
            "up_axis": 2,
            "start_step": PHASE_APPROACH_END,
            "end_step": PHASE_CARRY_END,
        },
    )

    palm_under_2_B = RewTerm(
        func=rew_mdp.windowed_palm_under_tabletop_reward,
        weight=2.00,
        params={
            "command_name": "motion2",
            "body_names": ["right_wrist_yaw_link"],  # track2: 右手主支撑
            "tabletop_dims": TABLE_GRASP_DIMS,
            "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
            "target_gap": 0.01,
            "std_z": 0.03,
            "xy_margin": 0.015,
            "std_xy": 0.07,
            "long_axis": 0,
            "short_axis": 1,
            "up_axis": 2,
            "start_step": PHASE_APPROACH_END,
            "end_step": PHASE_CARRY_END,
        },
    )

    aux_hand_rel_1_B = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=0.25,
        params={
            "command_name": "motion",
            "body_names": ["right_wrist_yaw_link"],  # track1: 右手辅助
            "std": 0.16,
            "object_frame_offset_local": TRACK1_SUPPORT_FRAME_OFFSET_LOCAL,
            "start_step": PHASE_APPROACH_END,
            "end_step": PHASE_CARRY_END,
        },
    )
    aux_hand_rel_2_B = RewTerm(
        func=rew_mdp.windowed_motion_hand_object_relative_position_error_exp,
        weight=0.25,
        params={
            "command_name": "motion2",
            "body_names": ["left_wrist_yaw_link"],   # track2: 左手辅助
            "std": 0.16,
            "object_frame_offset_local": TRACK2_SUPPORT_FRAME_OFFSET_LOCAL,
            "start_step": PHASE_APPROACH_END,
            "end_step": PHASE_CARRY_END,
        },
    )

    object_ref_z_B = RewTerm(
        func=rew_mdp.windowed_object_ref_z_reward,
        weight=0.90,
        params={
            "command_name": "motion",
            "std": 0.06,
            "start_step": PHASE_APPROACH_END,
            "end_step": PHASE_CARRY_END,
        },
    )

    object_pos_B = RewTerm(
        func=rew_mdp.windowed_motion_object_position_error_exp,
        weight=1.20,
        params={
            "command_name": "motion",
            "std": 0.30,
            "start_step": PHASE_APPROACH_END,
            "end_step": PHASE_CARRY_END,
        },
    )

    # ------------------------------------------------------------------
    # 5) Stage C: 放下
    # ------------------------------------------------------------------
    place_to_floor_C1 = RewTerm(
        func=rew_mdp.windowed_place_to_floor_reward,
        weight=2.00,
        params={
            "asset_cfg": SceneEntityCfg("table"),
            "box_dims": TABLE_GRASP_DIMS,
            "floor_z": 0.0,
            "target_offset": 0.0,
            "object_bottom_offset": TABLE_ROOT_HEIGHT_ON_GROUND,
            "std": 0.06,
            "command_name": "motion",
            "start_step": PHASE_CARRY_END,
            "end_step": PHASE_PLACE_END,
        },
    )

    object_pos_C1 = RewTerm(
        func=rew_mdp.windowed_motion_object_position_error_exp,
        weight=0.30,
        params={
            "command_name": "motion",
            "std": 0.22,
            "start_step": PHASE_CARRY_END,
            "end_step": PHASE_PLACE_END,
        },
    )

    # ------------------------------------------------------------------
    # 6) light regularization
    # ------------------------------------------------------------------
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.002)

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
        weight=-0.03,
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
        weight=-0.03,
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
class TableRewardsDualPretrainCfg:
    """Stage-1 pretraining rewards: body imitation + pair formation only."""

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
        params={"command_name": "motion", "std": 0.30},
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

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)

    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_limit2 = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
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
    # 末端执行器位置偏差过大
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
    #         asset_cfg=SceneEntityCfg("table"),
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
    #         asset_cfg=SceneEntityCfg("table"),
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
    #     "asset_cfg": SceneEntityCfg("table"),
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
class TableTrackingDualEnvCfg(ManagerBasedRLEnvCfg):
    """Two-robot imitation tracking env."""

    scene: TableDualSceneCfg = TableDualSceneCfg(num_envs=1024, env_spacing=2.5)

    observations: ObservationsDualCfg = ObservationsDualCfg()
    actions: ActionsDualCfg = ActionsDualCfg()
    commands: TableCommandsDualCfg = TableCommandsDualCfg()

    rewards: TableRewardsDualCfg = TableRewardsDualCfg()
    terminations: TerminationsDualCfg = TerminationsDualCfg()
    events: EventDualCfg = EventDualCfg()
    curriculum: CurriculumDualCfg = CurriculumDualCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = CLIP_TOTAL_FRAMES / CLIP_FPS + 0.2  # rooted table clip length + small margin

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # viewer settings (cinematic 3/4 view)
        # Tip: keep the viewer centered on the rooted table object so both robots stay in frame.
        # self.viewer.origin_type = "asset_root"
        # self.viewer.asset_name = "table"
        # self.viewer.eye = (2.9, -2.4, 0.95)  # lower 3/4 view: include legs
        # (optional; only if your IsaacLab version exposes these fields)
        if hasattr(self.viewer, "env_index"):
            self.viewer.env_index = 0
        if hasattr(self.viewer, "lookat"):
            self.viewer.lookat = (0.0, 0.0, 0.74)
        elif hasattr(self.viewer, "target"):
            self.viewer.target = (0.0, 0.0, 0.74)

        # self.viewer.eye = (1.5, 1.5, 1.5)
        # self.viewer.origin_type = "asset_root"
        # self.viewer.asset_name = "robot"


@configclass
class TableTrackingDualPretrainEnvCfg(ManagerBasedRLEnvCfg):
    """Two-robot table prior pretraining env (no real table in the scene)."""

    scene: TableDualScenePretrainCfg = TableDualScenePretrainCfg(num_envs=1024, env_spacing=2.5)

    observations: ObservationsDualCfg = ObservationsDualCfg()
    actions: ActionsDualCfg = ActionsDualCfg()
    commands: TableCommandsDualPretrainCfg = TableCommandsDualPretrainCfg()

    rewards: TableRewardsDualPretrainCfg = TableRewardsDualPretrainCfg()
    terminations: TerminationsDualCfg = TerminationsDualCfg()
    events: EventDualCfg = EventDualCfg()
    curriculum: CurriculumDualCfg = CurriculumDualCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = CLIP_TOTAL_FRAMES / CLIP_FPS + 0.2

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        if hasattr(self.viewer, "env_index"):
            self.viewer.env_index = 0
        if hasattr(self.viewer, "lookat"):
            self.viewer.lookat = (0.0, 0.0, 0.74)
        elif hasattr(self.viewer, "target"):
            self.viewer.target = (0.0, 0.0, 0.74)

