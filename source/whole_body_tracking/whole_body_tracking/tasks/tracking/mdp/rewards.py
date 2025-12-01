from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommandWithObject

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward

def motion_object_position_error_exp(env, command_name: str, std: float):
    """模仿 HDMI: 位置误差 -> exp(-||Δp|| / sigma)"""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    # ref - sim 的 L2 误差
    pos_err = torch.norm(cmd.object_pos_w - cmd.robot_object_pos_w, dim=-1)

    # 注意：这里用的是 exp(-err / std)，而不是 exp(-(err/std)**2)
    rew = torch.exp(- pos_err / std)
    return rew


def motion_object_orientation_error_exp(env, command_name: str, std: float):
    """模仿 HDMI: 姿态角度误差 -> exp(- angle / sigma)"""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    # quat_error_magnitude 本质上就是“两个姿态之间的旋转角度 |Δθ|”
    # 和 HDMI 的 axis_angle_from_quat(...).norm(dim=-1) 是一个意思
    angle_err = quat_error_magnitude(cmd.object_quat_w, cmd.robot_object_quat_w)

    # 同样用 exp(- angle / std)
    rew = torch.exp(- angle_err / std)
    return rew

def motion_hand_object_relative_position_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str] | None = None,
) -> torch.Tensor:
    """
    参考动作里：hand 与 object 的相对位置
    VS 仿真里：hand 与 object 的相对位置

    误差小 => 奖励大。用于鼓励“双手像数据集那样夹住箱子”。
    """
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(cmd, body_names)  # e.g. ["left_wrist_yaw_link"]

    # [num_envs, num_bodies, 3]
    ref_body_pos = cmd.body_pos_w[:, body_indexes]
    sim_body_pos = cmd.robot_body_pos_w[:, body_indexes]

    # [num_envs, 1, 3]
    ref_obj_pos = cmd.object_pos_w[:, None, :]
    sim_obj_pos = cmd.robot_object_pos_w[:, None, :]

    # 相对位置（手相对箱子）
    ref_rel = ref_body_pos - ref_obj_pos
    sim_rel = sim_body_pos - sim_obj_pos

    # L2 误差对 body 求平均 -> [num_envs]
    error = torch.norm(ref_rel - sim_rel, dim=-1).mean(-1)

    # 类似 HDMI：exp(- error / std)
    return torch.exp(- error / std)

def object_height_above_threshold(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    height_thres: float,
    fall_thres: float,
) -> torch.Tensor:
    """
    箱子抬得越高越好：
    - z <= fall_thres   => 0
    - z >= height_thres => 1
    - 中间线性插值
    """
    obj: RigidObject = env.scene[asset_cfg.name]
    z = obj.data.root_pos_w[:, 2]

    r = (z - fall_thres) / (height_thres - fall_thres)
    r = torch.clamp(r, 0.0, 1.0)
    return r