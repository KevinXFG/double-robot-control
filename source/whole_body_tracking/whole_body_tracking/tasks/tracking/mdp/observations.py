from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms
import isaaclab.utils.math as math_utils

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommandWithObject
from isaaclab.utils.math import quat_rotate_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _default_hand_point_offset_local(body_name: str) -> tuple[float, float, float]:
    """Approximate palm-center offsets for wrist links."""
    name = body_name.lower()
    if "left" in name and "wrist" in name:
        return (0.04, 0.05, 0.0)
    if "right" in name and "wrist" in name:
        return (0.04, -0.05, 0.0)
    return (0.04, 0.0, 0.0)


def _apply_point_offset_world(
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
    offset_local: tuple[float, float, float],
) -> torch.Tensor:
    off = torch.tensor(offset_local, device=pos_w.device, dtype=pos_w.dtype)
    off_w = math_utils.quat_apply(quat_w, off.view(1, 3).expand(pos_w.shape[0], 3))
    return pos_w + off_w


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)

def object_pos_b(env, command_name: str) -> torch.Tensor:
    """Object position in robot anchor(base) frame."""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    pos_b, _ = subtract_frame_transforms(
        cmd.robot_anchor_pos_w,
        cmd.robot_anchor_quat_w,
        cmd.robot_object_pos_w,
        cmd.robot_object_quat_w,
    )
    return pos_b.view(env.num_envs, -1)

def object_ori_b(env, command_name: str):
    """Object orientation in robot anchor frame (2D rot repr)."""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    _, ori_b = subtract_frame_transforms(
        cmd.robot_anchor_pos_w,
        cmd.robot_anchor_quat_w,
        cmd.robot_object_pos_w,
        cmd.robot_object_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(env.num_envs, -1)

def object_lin_vel_b(env, command_name: str):
    """Object linear velocity in robot anchor frame."""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    # world -> base
    v_b = quat_rotate_inverse(cmd.robot_anchor_quat_w, cmd.obj.data.root_lin_vel_w)
    return v_b.view(env.num_envs, -1)

def object_ang_vel_b(env, command_name: str):
    """Object angular velocity in robot anchor frame."""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    w_b = quat_rotate_inverse(cmd.robot_anchor_quat_w, cmd.obj.data.root_ang_vel_w)
    return w_b.view(env.num_envs, -1)


def hand_pos_rel_object_b(
    env: ManagerBasedEnv,
    command_name: str,
    hand_body_name: str,
    palm_offset_local: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Palm-point observation: approximate palm position in the object frame."""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene["robot"]

    hand_idx = robot.body_names.index(hand_body_name)
    hand_pos = robot.data.body_pos_w[:, hand_idx]
    hand_quat = robot.data.body_quat_w[:, hand_idx]

    if palm_offset_local is None:
        palm_offset_local = _default_hand_point_offset_local(hand_body_name)
    palm_pos = _apply_point_offset_world(hand_pos, hand_quat, palm_offset_local)

    pos_rel, _ = subtract_frame_transforms(
        cmd.robot_object_pos_w,
        cmd.robot_object_quat_w,
        palm_pos,
        hand_quat,
    )
    return pos_rel.view(env.num_envs, -1)

