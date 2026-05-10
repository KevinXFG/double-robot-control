from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommandWithObject
from isaaclab.utils.math import quat_rotate_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Anchor(body) linear velocity in world frame (3D)."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.robot_anchor_lin_vel_w.view(env.num_envs, -1)

def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Anchor(body) angular velocity in world frame (3D)."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.robot_anchor_ang_vel_w.view(env.num_envs, -1)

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


def hand_pos_rel_object_b(env: ManagerBasedEnv, command_name: str, hand_body_name: str) -> torch.Tensor:
    """手在物体坐标系下的位置（用于双手夹箱子的观测）"""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    robot: Articulation = cmd.robot

    hand_idx = robot.body_names.index(hand_body_name)
    hand_pos = robot.data.body_pos_w[:, hand_idx]
    hand_quat = robot.data.body_quat_w[:, hand_idx]

    # 用箱子作为参考坐标系，计算手在箱子坐标系中的位置
    pos_rel, _ = subtract_frame_transforms(
        cmd.robot_object_pos_w,
        cmd.robot_object_quat_w,
        hand_pos,
        hand_quat,
    )
    return pos_rel.view(env.num_envs, -1)



def robot_joint_pos_rel(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Joint positions relative to the articulation default pose (q - q_default)."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    # default_joint_pos is (num_envs, dof)
    q_default = command.robot.data.default_joint_pos
    return (command.robot_joint_pos - q_default).view(env.num_envs, -1)


def robot_joint_vel_rel(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Joint velocities (dq)."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.robot_joint_vel.view(env.num_envs, -1)
