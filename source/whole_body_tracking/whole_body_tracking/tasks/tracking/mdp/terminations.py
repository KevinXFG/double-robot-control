from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand, MotionCommandWithObject
from whole_body_tracking.tasks.tracking.mdp.rewards import _get_body_indexes
from whole_body_tracking.tasks.tracking.mdp import rewards as rew_mdp


def bad_anchor_pos(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > threshold


def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > threshold


def bad_anchor_ori(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, threshold: float
) -> torch.Tensor:
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    command: MotionCommand = env.command_manager.get_term(command_name)
    motion_projected_gravity_b = math_utils.quat_rotate_inverse(command.anchor_quat_w, asset.data.GRAVITY_VEC_W)

    robot_projected_gravity_b = math_utils.quat_rotate_inverse(command.robot_anchor_quat_w, asset.data.GRAVITY_VEC_W)

    return (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > threshold


def bad_motion_body_pos(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.norm(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes], dim=-1)
    return torch.any(error > threshold, dim=-1)


def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.abs(command.body_pos_relative_w[:, body_indexes, -1] - command.robot_body_pos_w[:, body_indexes, -1])
    return torch.any(error > threshold, dim=-1)



def hand_object_rel_pos_error_gt_when_lifted(
    env: ManagerBasedRLEnv,
    command_name: str,
    body_names: list[str],
    raised_thres: float = 0.29,
    err_thres: float = 0.18,
) -> torch.Tensor:
    """Terminate if, during the *lift* phase, the robot hands are far from the reference grasp (relative to the box).

    - Lift phase is detected from the **reference** object z: cmd.object_pos_w[:,2] > raised_thres.
    - Error is computed in the box-centered frame using relative positions: (hand - box_center).
    """
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    # [N, n_hands, 3]
    body_idx = _get_body_indexes(cmd, body_names)
    ref_hand_pos = cmd.body_pos_w[:, body_idx]
    sim_hand_pos = cmd.robot_body_pos_w[:, body_idx]

    # [N, 1, 3] for broadcasting
    ref_obj_pos = cmd.object_pos_w.unsqueeze(1)
    sim_obj_pos = cmd.robot_object_pos_w.unsqueeze(1)

    # relative position error (mean over hands)
    rel_err = torch.norm((ref_hand_pos - ref_obj_pos) - (sim_hand_pos - sim_obj_pos), dim=-1).mean(dim=1)

    lifted = cmd.object_pos_w[:, 2] > raised_thres
    return lifted & (rel_err > err_thres)
def object_drop_relative_to_ref(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    raised_thres: float,
    drop_margin: float,
) -> torch.Tensor:
    """
    任务型 object_drop：
    - 当参考轨迹里的箱子已经被举起来 (z_ref > raised_thres)
    - 且实际箱子明显更低 (z_ref - z_sim > drop_margin)
    时，认为箱子“掉了”，episode 结束。
    """
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    obj: RigidObject = env.scene[asset_cfg.name]

    # 参考箱子高度 (已经加上 env_origins 了)
    z_ref = cmd.object_pos_w[:, 2]
    # 仿真箱子高度
    z_sim = obj.data.root_pos_w[:, 2]

    # 参考轨迹上，这一时刻应该是“抬着箱子”的阶段
    carrying = z_ref > raised_thres   # 比如 > 0.4

    # 实际高度比参考低了很多，认为“掉下去了”
    dropped = (z_ref - z_sim) > drop_margin   # 比如差了 > 0.2

    # 只有在应该抬着的时候掉下去了才算失败
    return carrying & dropped

def _quat_to_roll_pitch_wxyz(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = torch.asin(torch.clamp(sinp, -1.0, 1.0))
    return roll, pitch


def anchor_xy_far_from_midfoot(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    left_foot_name: str = "left_ankle_roll_link",
    right_foot_name: str = "right_ankle_roll_link",
    threshold: float = 0.18,
    raised_thres: float = 0.22,
) -> torch.Tensor:
    """Terminate when the anchor drifts too far from the support center during the lift phase."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    left_idx = asset.body_names.index(left_foot_name)
    right_idx = asset.body_names.index(right_foot_name)

    mid_xy = 0.5 * (asset.data.body_pos_w[:, left_idx, :2] + asset.data.body_pos_w[:, right_idx, :2])
    anchor_xy = cmd.robot_anchor_pos_w[:, :2]
    err = torch.norm(anchor_xy - mid_xy, dim=-1)
    lifted = cmd.object_pos_w[:, 2] > float(raised_thres)
    return lifted & (err > float(threshold))


def body_pitch_roll_too_large_when_lifted(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    body_name: str = "torso_link",
    raised_thres: float = 0.22,
    pitch_threshold: float = 0.55,
    roll_threshold: float = 0.45,
) -> torch.Tensor:
    """Terminate when the torso tilt becomes too large once the motion enters the lift phase."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    body_idx = asset.body_names.index(body_name)
    quat = asset.data.body_quat_w[:, body_idx]
    roll, pitch = _quat_to_roll_pitch_wxyz(quat)

    lifted = cmd.object_pos_w[:, 2] > float(raised_thres)
    bad_tilt = (pitch.abs() > float(pitch_threshold)) | (roll.abs() > float(roll_threshold))
    return lifted & bad_tilt

def slip_when_lifted_by_pair_grasp(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    command_name_1: str,
    command_name_2: str,
    body_names: list[str],
    lifted_z: float = 0.22,
    q_thres: float = 0.18,
    warmup_steps: int = 20,
    # --- grasp params (explicit, so IsaacLab accepts cfg keys) ---
    box_dims: tuple[float, float, float] = (0.69, 0.425, 0.34),
    between_axis: int = 1,
    long_axis: int = 0,
    up_axis: int = 2,
    end_margin: float = 0.12,
    std_face: float = 0.10,
    std_end: float = 0.10,
    z_band: float = 0.18,
    std_z: float = 0.12,
    std_same_face: float = 0.14,
    inside_margin: float = 0.015,
    std_inside: float = 0.08,
    auto_face_sign: bool = True,
    hand_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    obj: RigidObject = env.scene[asset_cfg.name]
    z = obj.data.root_pos_w[:, 2]
    warm = env.episode_length_buf > int(warmup_steps)
    lifted = z > float(lifted_z)

    q = rew_mdp.pair_grasp_quality_min_complex(
        env,
        command_name_1=command_name_1,
        command_name_2=command_name_2,
        body_names=body_names,
        box_dims=box_dims,
        between_axis=between_axis,
        long_axis=long_axis,
        up_axis=up_axis,
        end_margin=end_margin,
        std_face=std_face,
        std_end=std_end,
        z_band=z_band,
        std_z=std_z,
        std_same_face=std_same_face,
        inside_margin=inside_margin,
        std_inside=std_inside,
        auto_face_sign=auto_face_sign,
        hand_offset_local=hand_offset_local,
    )
    return warm & lifted & (q < float(q_thres))


def drop_event_when_falling_by_pair_grasp(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    command_name_1: str,
    command_name_2: str,
    body_names: list[str],
    drop_z: float = 0.20,
    vz_thres: float = 0.35,
    warmup_steps: int = 20,
    use_ref_carry_phase: bool = True,
    ref_raised_thres: float = 0.27,
    # --- keep the same explicit grasp params so cfg keys are accepted ---
    box_dims: tuple[float, float, float] = (0.69, 0.425, 0.34),
    between_axis: int = 1,
    long_axis: int = 0,
    up_axis: int = 2,
    end_margin: float = 0.12,
    std_face: float = 0.10,
    std_end: float = 0.10,
    z_band: float = 0.18,
    std_z: float = 0.12,
    std_same_face: float = 0.14,
    inside_margin: float = 0.015,
    std_inside: float = 0.08,
    auto_face_sign: bool = True,
    hand_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    obj: RigidObject = env.scene[asset_cfg.name]
    z = obj.data.root_pos_w[:, 2]
    vz = obj.data.root_lin_vel_w[:, 2]

    warm = env.episode_length_buf > int(warmup_steps)
    dropped = (z < float(drop_z)) & (vz < -float(vz_thres))

    if use_ref_carry_phase:
        cmd1: MotionCommandWithObject = env.command_manager.get_term(command_name_1)
        carrying = cmd1.object_pos_w[:, 2] > float(ref_raised_thres)
    else:
        q = rew_mdp.pair_grasp_quality_min_complex(
            env,
            command_name_1=command_name_1,
            command_name_2=command_name_2,
            body_names=body_names,
            box_dims=box_dims,
            between_axis=between_axis,
            long_axis=long_axis,
            up_axis=up_axis,
            end_margin=end_margin,
            std_face=std_face,
            std_end=std_end,
            z_band=z_band,
            std_z=std_z,
            std_same_face=std_same_face,
            inside_margin=inside_margin,
            std_inside=std_inside,
            auto_face_sign=auto_face_sign,
            hand_offset_local=hand_offset_local,
        )
        carrying = q > 0.25

    return warm & carrying & dropped

def motion_clip_end(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    """Terminate when the reference motion reaches its last frame."""
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    if hasattr(cmd, "clip_end"):
        return cmd.clip_end
    if hasattr(cmd, "clip_ended"):
        return cmd.clip_ended
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

def robots_too_close_xy(
    env: "ManagerBasedRLEnv",
    asset_name_1: str = "robot",
    asset_name_2: str = "robot2",
    min_dist: float = 0.78,
    warmup_steps: int = 20,
) -> torch.Tensor:
    """Terminate when the two robot bases are too close in the XY plane."""
    r1: Articulation = env.scene[asset_name_1]
    r2: Articulation = env.scene[asset_name_2]
    d = torch.norm(r2.data.root_pos_w[:, :2] - r1.data.root_pos_w[:, :2], dim=-1)
    warm = env.episode_length_buf > int(warmup_steps)
    return warm & (d < float(min_dist))