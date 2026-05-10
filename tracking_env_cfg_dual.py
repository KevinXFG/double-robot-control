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

from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import whole_body_tracking.tasks.tracking.mdp as mdp
from whole_body_tracking.tasks.tracking.mdp import observations as obs_mdp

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
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )

    # two robots
    robot: ArticulationCfg = MISSING
    robot2: ArticulationCfg = MISSING

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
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

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        # keep always-resample only on reset/end (effectively "never" by time)
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )

    # NOTE: motion2 follows motion's time_steps + root randomization (sync_with="motion")
    motion2 = mdp.MotionCommandCfg(
        asset_name="robot2",
        sync_with="motion",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )


@configclass
class ActionsDualCfg:
    """Two joint position action terms (one per robot)."""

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
            func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.25, n_max=0.25)
        )
        motion1_anchor_ori_b = ObsTerm(
            func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base1_lin_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion"}, noise=Unoise(n_min=-0.5, n_max=0.5)
        )
        base1_ang_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion"}, noise=Unoise(n_min=-0.2, n_max=0.2)
        )
        joint1_pos = ObsTerm(
            func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint1_vel = ObsTerm(
            func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion"}, noise=Unoise(n_min=-0.5, n_max=0.5)
        )

        # --- robot2 ---
        command2 = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion2"})
        motion2_anchor_pos_b = ObsTerm(
            func=obs_mdp.motion_anchor_pos_b, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.25, n_max=0.25)
        )
        motion2_anchor_ori_b = ObsTerm(
            func=obs_mdp.motion_anchor_ori_b, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base2_lin_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_lin_vel_w, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.5, n_max=0.5)
        )
        base2_ang_vel_w = ObsTerm(
            func=obs_mdp.robot_anchor_ang_vel_w, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.2, n_max=0.2)
        )
        joint2_pos = ObsTerm(
            func=obs_mdp.robot_joint_pos_rel, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint2_vel = ObsTerm(
            func=obs_mdp.robot_joint_vel_rel, params={"command_name": "motion2"}, noise=Unoise(n_min=-0.5, n_max=0.5)
        )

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
            "action_term_name": "joint_pos",
        },
    )
    add_joint_default_pos2 = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot2", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
            "action_term_name": "joint_pos2",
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
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )


# -------------------------
# MDP: rewards
# -------------------------

@configclass
class RewardsDualCfg:
    """Sum of two imitation rewards (scaled so total magnitude stays close to single-robot)."""

    # robot1 (weights /2)
    motion1_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp, weight=0.25, params={"command_name": "motion", "std": 0.3}
    )
    motion1_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp, weight=0.25, params={"command_name": "motion", "std": 0.4}
    )
    motion1_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.3}
    )
    motion1_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.4}
    )
    motion1_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp, weight=0.5, params={"command_name": "motion", "std": 1.0}
    )
    motion1_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp, weight=0.5, params={"command_name": "motion", "std": 3.14}
    )

    # robot2 (weights /2)
    motion2_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp, weight=0.25, params={"command_name": "motion2", "std": 0.3}
    )
    motion2_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp, weight=0.25, params={"command_name": "motion2", "std": 0.4}
    )
    motion2_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp, weight=0.5, params={"command_name": "motion2", "std": 0.3}
    )
    motion2_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp, weight=0.5, params={"command_name": "motion2", "std": 0.4}
    )
    motion2_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp, weight=0.5, params={"command_name": "motion2", "std": 1.0}
    )
    motion2_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp, weight=0.5, params={"command_name": "motion2", "std": 3.14}
    )

    # shared regularization
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)

    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
    )
    joint_limit2 = RewTerm(
        func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": SceneEntityCfg("robot2", joint_names=[".*"])}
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
            "body_names": ["left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"],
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
            "body_names": ["left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"],
        },
    )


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
        self.episode_length_s = 10.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
