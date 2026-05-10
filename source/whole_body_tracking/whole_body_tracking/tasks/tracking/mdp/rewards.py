from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject, Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude
import isaaclab.utils.math as math_utils

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommandWithObject

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _apply_point_offset_world(
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
    offset_local: tuple[float, float, float],
) -> torch.Tensor:
    """Shift a link-origin point to a point offset expressed in the link local frame."""
    off = torch.tensor(offset_local, device=pos_w.device, dtype=pos_w.dtype)
    p = pos_w.reshape(-1, 3)
    q = quat_w.reshape(-1, 4)
    off_rep = off.view(1, 3).expand(p.shape[0], 3)
    off_w = math_utils.quat_apply(q, off_rep)
    return (p + off_w).reshape(pos_w.shape)


def _shift_object_frame_origin(
    obj_pos_w: torch.Tensor,
    obj_quat_w: torch.Tensor,
    offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Shift the object-frame origin by a local offset.

    This is useful for rooted CAD assets whose simulation root is not at the
    semantic grasp center. Example: a table USD rooted on one leg/bottom corner.
    """
    if offset_local == (0.0, 0.0, 0.0):
        return obj_pos_w
    off = torch.tensor(offset_local, device=obj_pos_w.device, dtype=obj_pos_w.dtype).view(1, 3)
    off_w = math_utils.quat_apply(obj_quat_w, off.expand(obj_pos_w.shape[0], 3))
    return obj_pos_w + off_w


def _default_hand_point_offset_local(body_name: str) -> tuple[float, float, float]:
    """Approximate palm-center offsets for wrist links.

    The exact sign may depend on the wrist-link frame convention, but these defaults
    usually work better than using the wrist-link origin directly for box grasping.
    """
    name = body_name.lower()
    if "left" in name and "wrist" in name:
        return (0.09, 0.045, 0.0)
    if "right" in name and "wrist" in name:
        return (0.09, -0.045, 0.0)
    return (0.09, 0.0, 0.0)


def _body_point_offsets_local(
    body_names: list[str],
    device: torch.device,
    dtype: torch.dtype,
    palm_offset_local: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    offsets = [palm_offset_local if palm_offset_local is not None else _default_hand_point_offset_local(name) for name in body_names]
    return torch.tensor(offsets, device=device, dtype=dtype)


def _apply_body_point_offsets_world(
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
    offsets_local: torch.Tensor,
) -> torch.Tensor:
    """Apply per-body local offsets to batched body world positions.

    pos_w: [N, B, 3]
    quat_w: [N, B, 4]
    offsets_local: [B, 3]
    """
    num_envs, num_bodies = pos_w.shape[:2]
    p = pos_w.reshape(-1, 3)
    q = quat_w.reshape(-1, 4)
    off = offsets_local.unsqueeze(0).expand(num_envs, num_bodies, 3).reshape(-1, 3)
    off_w = math_utils.quat_apply(q, off)
    return (p + off_w).reshape(num_envs, num_bodies, 3)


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
    palm_offset_local: tuple[float, float, float] | None = None,
    object_frame_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Palm-point version of hand-object relative position tracking.

    Instead of comparing wrist-link origins to the box, this compares approximate
    palm contact points to the box. That usually matches actual grasp quality better,
    especially when one wrist origin looks aligned but the palm is still floating.
    """
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(cmd, body_names)
    selected_body_names = [cmd.cfg.body_names[i] for i in body_indexes]

    ref_body_pos = cmd.body_pos_w[:, body_indexes]
    ref_body_quat = cmd.body_quat_w[:, body_indexes]
    sim_body_pos = cmd.robot_body_pos_w[:, body_indexes]
    sim_body_quat = cmd.robot_body_quat_w[:, body_indexes]

    offsets_local = _body_point_offsets_local(
        selected_body_names,
        device=ref_body_pos.device,
        dtype=ref_body_pos.dtype,
        palm_offset_local=palm_offset_local,
    )

    ref_palm_pos = _apply_body_point_offsets_world(ref_body_pos, ref_body_quat, offsets_local)
    sim_palm_pos = _apply_body_point_offsets_world(sim_body_pos, sim_body_quat, offsets_local)

    obj_off = torch.tensor(object_frame_offset_local, device=ref_body_pos.device, dtype=ref_body_pos.dtype).unsqueeze(0)
    ref_obj_pos = (cmd.object_pos_w + math_utils.quat_apply(cmd.object_quat_w, obj_off.repeat(cmd.object_pos_w.shape[0], 1)))[:, None, :]
    sim_obj_pos = (cmd.robot_object_pos_w + math_utils.quat_apply(cmd.robot_object_quat_w, obj_off.repeat(cmd.robot_object_pos_w.shape[0], 1)))[:, None, :]

    ref_rel = ref_palm_pos - ref_obj_pos
    sim_rel = sim_palm_pos - sim_obj_pos

    error = torch.norm(ref_rel - sim_rel, dim=-1).mean(-1)
    return torch.exp(-error / std)



def palm_under_tabletop_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    body_names: list[str],
    tabletop_dims: tuple[float, float, float],
    object_frame_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
    palm_offset_local: tuple[float, float, float] | None = None,
    target_gap: float = 0.015,
    std_z: float = 0.03,
    xy_margin: float = 0.02,
    std_xy: float = 0.08,
    long_axis: int = 0,
    short_axis: int = 1,
    up_axis: int = 2,
) -> torch.Tensor:
    """Encourage palm contact points to stay just under the tabletop slab.

    The semantic object frame is centered at ``object_frame_offset_local`` and shares
    the tracked object orientation. Positive reward requires the palm point to be
    inside the tabletop footprint while staying a small distance below the tabletop.
    """
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(cmd, body_names)
    selected_body_names = [cmd.cfg.body_names[i] for i in body_indexes]

    sim_body_pos = cmd.robot_body_pos_w[:, body_indexes]
    sim_body_quat = cmd.robot_body_quat_w[:, body_indexes]
    offsets_local = _body_point_offsets_local(
        selected_body_names,
        device=sim_body_pos.device,
        dtype=sim_body_pos.dtype,
        palm_offset_local=palm_offset_local,
    )
    palm_pos_w = _apply_body_point_offsets_world(sim_body_pos, sim_body_quat, offsets_local)

    obj_off = torch.tensor(object_frame_offset_local, device=sim_body_pos.device, dtype=sim_body_pos.dtype).unsqueeze(0)
    obj_frame_pos_w = cmd.robot_object_pos_w + math_utils.quat_apply(cmd.robot_object_quat_w, obj_off.repeat(cmd.robot_object_pos_w.shape[0], 1))

    N, H, _ = palm_pos_w.shape
    rel_w = palm_pos_w - obj_frame_pos_w.unsqueeze(1)
    rel_flat = rel_w.reshape(N * H, 3)
    q_flat = cmd.robot_object_quat_w.repeat_interleave(H, dim=0)
    rel_b = math_utils.quat_rotate_inverse(q_flat, rel_flat).view(N, H, 3)

    half_long = float(tabletop_dims[long_axis]) * 0.5 - float(xy_margin)
    half_short = float(tabletop_dims[short_axis]) * 0.5 - float(xy_margin)
    top_thickness = float(tabletop_dims[up_axis])
    target_z = -(top_thickness + float(target_gap))

    x = rel_b[..., long_axis]
    y = rel_b[..., short_axis]
    z = rel_b[..., up_axis]

    r_z = torch.exp(-((z - target_z) ** 2) / max(float(std_z), 1e-6) ** 2)
    x_excess = torch.relu(x.abs() - max(half_long, 1e-4))
    y_excess = torch.relu(y.abs() - max(half_short, 1e-4))
    r_xy = torch.exp(-((x_excess ** 2 + y_excess ** 2)) / max(float(std_xy), 1e-6) ** 2)

    return torch.clamp((r_z * r_xy).mean(dim=1), 0.0, 1.0)


def windowed_motion_hand_object_relative_position_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.06,
    body_names: list[str] | None = None,
    palm_offset_local: tuple[float, float, float] | None = None,
    object_frame_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    base = motion_hand_object_relative_position_error_exp(
        env=env,
        command_name=command_name,
        std=std,
        body_names=body_names,
        palm_offset_local=palm_offset_local,
        object_frame_offset_local=object_frame_offset_local,
    )
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask


def windowed_palm_under_tabletop_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    tabletop_dims: tuple[float, float, float] = (1.0, 0.7, 0.0045),
    object_frame_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
    palm_offset_local: tuple[float, float, float] | None = None,
    target_gap: float = 0.015,
    std_z: float = 0.03,
    xy_margin: float = 0.02,
    std_xy: float = 0.08,
    long_axis: int = 0,
    short_axis: int = 1,
    up_axis: int = 2,
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    if body_names is None:
        body_names = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    base = palm_under_tabletop_reward(
        env=env,
        command_name=command_name,
        body_names=body_names,
        tabletop_dims=tabletop_dims,
        object_frame_offset_local=object_frame_offset_local,
        palm_offset_local=palm_offset_local,
        target_gap=target_gap,
        std_z=std_z,
        xy_margin=xy_margin,
        std_xy=std_xy,
        long_axis=long_axis,
        short_axis=short_axis,
        up_axis=up_axis,
    )
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask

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

def _wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return (x + torch.pi) % (2 * torch.pi) - torch.pi


def _yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    """q: [N,4] (w,x,y,z) -> yaw [N]"""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def pair_keep_relative_xy_exp(
    env,
    asset_name_1: str = "robot",
    asset_name_2: str = "robot2",
    target_rel_xy: tuple[float, float] = (0.0, 0.8),
    std: float = 0.25,
) -> torch.Tensor:
    """
    保持 robot2 相对 robot1 的“横向队形”(robot1 yaw 坐标系下)：
    rel_xy_b = R(-yaw1) @ (p2 - p1)_xy
    Reward = exp( -|| rel_xy_b - target_rel_xy ||^2 / std^2 )
    """
    r1: Articulation = env.scene[asset_name_1]
    r2: Articulation = env.scene[asset_name_2]

    p1 = r1.data.root_pos_w[:, :2]  # [N,2]
    p2 = r2.data.root_pos_w[:, :2]  # [N,2]
    rel_w = p2 - p1                 # [N,2]

    yaw1 = _yaw_from_quat_wxyz(r1.data.root_quat_w)  # [N]
    c = torch.cos(yaw1)
    s = torch.sin(yaw1)

    # world -> robot1 yaw frame: R(-yaw) * rel
    rel_b_x =  c * rel_w[:, 0] + s * rel_w[:, 1]
    rel_b_y = -s * rel_w[:, 0] + c * rel_w[:, 1]
    rel_b = torch.stack([rel_b_x, rel_b_y], dim=-1)  # [N,2]

    target = torch.tensor(target_rel_xy, device=rel_b.device, dtype=rel_b.dtype).unsqueeze(0)
    err2 = torch.sum((rel_b - target) ** 2, dim=-1)
    return torch.exp(-err2 / (std ** 2))




def pair_root_xy_too_close_penalty(
    env,
    asset_name_1: str = "robot",
    asset_name_2: str = "robot2",
    min_dist: float = 0.92,
    scale: float = 0.12,
) -> torch.Tensor:
    """Penalty that grows when the two robot bases become too close in the XY plane.

    Return value is >= 0 and should be used with a negative reward weight.
    When d >= min_dist, penalty = 0. Otherwise penalty increases quadratically.
    """
    r1: Articulation = env.scene[asset_name_1]
    r2: Articulation = env.scene[asset_name_2]

    p1 = r1.data.root_pos_w[:, :2]
    p2 = r2.data.root_pos_w[:, :2]
    d = torch.norm(p2 - p1, dim=-1)

    violation = torch.clamp(float(min_dist) - d, min=0.0)
    return (violation / max(float(scale), 1.0e-6)) ** 2


def pair_yaw_align_exp(
    env,
    asset_name_1: str = "robot",
    asset_name_2: str = "robot2",
    std: float = 0.35,
) -> torch.Tensor:
    """两人朝向一致：Reward = exp( -(yaw2-yaw1)^2 / std^2 )"""
    r1: Articulation = env.scene[asset_name_1]
    r2: Articulation = env.scene[asset_name_2]

    yaw1 = _yaw_from_quat_wxyz(r1.data.root_quat_w)
    yaw2 = _yaw_from_quat_wxyz(r2.data.root_quat_w)
    dyaw = _wrap_to_pi(yaw2 - yaw1)
    return torch.exp(-(dyaw ** 2) / (std ** 2))


def pair_base_vel_match_exp(
    env,
    asset_name_1: str = "robot",
    asset_name_2: str = "robot2",
    std: float = 0.5,
) -> torch.Tensor:
    """两人 base 线速度一致：Reward = exp( -||v2-v1||^2 / std^2 )"""
    r1: Articulation = env.scene[asset_name_1]
    r2: Articulation = env.scene[asset_name_2]

    v1 = r1.data.root_lin_vel_w  # [N,3]
    v2 = r2.data.root_lin_vel_w  # [N,3]
    err2 = torch.sum((v2 - v1) ** 2, dim=-1)
    return torch.exp(-err2 / (std ** 2))


# ---------------------------------------------------------------------
# Extra shaping rewards for dual-object imitation
# ---------------------------------------------------------------------

def pair_relative_xy_to_ref_exp(
    env,
    command_name_1: str = "motion",
    command_name_2: str = "motion2",
    std: float = 0.2,
) -> torch.Tensor:
    """Keep the pair formation consistent with the reference at the current time step.

    We compare robot2 relative XY in robot1-yaw frame between:
      - reference anchors (from motion files)
      - simulated robot anchors

    Reward = exp( -|| (rel_sim_b - rel_ref_b) ||^2 / std^2 )
    """
    cmd1: MotionCommand = env.command_manager.get_term(command_name_1)
    cmd2: MotionCommand = env.command_manager.get_term(command_name_2)

    # Reference anchor positions (world)
    p1_ref = cmd1.anchor_pos_w[:, :2]
    p2_ref = cmd2.anchor_pos_w[:, :2]
    rel_ref_w = p2_ref - p1_ref

    # Simulated anchor positions (world)
    p1_sim = cmd1.robot_anchor_pos_w[:, :2]
    p2_sim = cmd2.robot_anchor_pos_w[:, :2]
    rel_sim_w = p2_sim - p1_sim

    # Rotate to robot1 yaw frame
    yaw1 = _yaw_from_quat_wxyz(cmd1.robot_anchor_quat_w)
    c = torch.cos(yaw1)
    s = torch.sin(yaw1)

    rel_ref_b = torch.stack([c * rel_ref_w[:, 0] + s * rel_ref_w[:, 1], -s * rel_ref_w[:, 0] + c * rel_ref_w[:, 1]], dim=-1)
    rel_sim_b = torch.stack([c * rel_sim_w[:, 0] + s * rel_sim_w[:, 1], -s * rel_sim_w[:, 0] + c * rel_sim_w[:, 1]], dim=-1)

    err2 = torch.sum((rel_sim_b - rel_ref_b) ** 2, dim=-1)
    denom = max(float(std) ** 2, 1e-6)
    return torch.exp(-err2 / denom)


def motion_object_linear_velocity_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 1.0,
) -> torch.Tensor:
    """Match object linear velocity to reference (aligned with the same reset delta as the robot root)."""
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    # Must be a MotionCommandWithObject (has .obj and motion has object_lin_vel_w)
    if not hasattr(cmd, "obj") or cmd.obj is None or not hasattr(cmd.motion, "object_lin_vel_w"):
        return torch.zeros(env.num_envs, device=env.device)

    dq = getattr(cmd, "_last_root_ori_delta", None)
    if dq is None:
        dq = torch.zeros((env.num_envs, 4), device=env.device)
        dq[:, 0] = 1.0

    v_ref = math_utils.quat_apply(dq, cmd.motion.object_lin_vel_w[cmd.time_steps])
    v_sim = cmd.obj.data.root_lin_vel_w
    err = torch.norm(v_ref - v_sim, dim=-1)
    return torch.exp(-err / max(float(std), 1e-6))


def motion_object_angular_velocity_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 2.0,
) -> torch.Tensor:
    """Match object angular velocity to reference (aligned with the same reset delta as the robot root)."""
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "obj") or cmd.obj is None or not hasattr(cmd.motion, "object_ang_vel_w"):
        return torch.zeros(env.num_envs, device=env.device)

    dq = getattr(cmd, "_last_root_ori_delta", None)
    if dq is None:
        dq = torch.zeros((env.num_envs, 4), device=env.device)
        dq[:, 0] = 1.0

    w_ref = math_utils.quat_apply(dq, cmd.motion.object_ang_vel_w[cmd.time_steps])
    w_sim = cmd.obj.data.root_ang_vel_w
    err = torch.norm(w_ref - w_sim, dim=-1)
    return torch.exp(-err / max(float(std), 1e-6))


def object_ang_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Small damping term: penalize object wobble (angular speed)."""
    obj: RigidObject = env.scene[asset_cfg.name]
    w = obj.data.root_ang_vel_w
    return torch.sum(w * w, dim=-1)

# ======================================================================================
# Lift-first (simple): grasp_quality + gated_lift_reward
# - NO hand coordinate frame needed
# - Only uses: box frame + wrist positions (+ anchor to choose face sign)
# ======================================================================================

def grasp_quality_box_wrist_simple(
    env: "ManagerBasedRLEnv",
    command_name: str,
    body_names: list[str],
    box_dims: tuple[float, float, float] = (0.69, 0.425, 0.34),
    between_axis: int = 1,   # box left-right axis
    long_axis: int = 0,      # box long axis
    up_axis: int = 2,        # box up axis
    end_margin: float = 0.12,
    z_band: float = 0.18,    # hands should be within +/- z_band around box center in box frame
    std: float = 0.10,       # one std for all soft terms (keep it simple)
    inside_margin: float = 0.015,
    auto_face_sign: bool = True,
    face_sign: float = 1.0,
    hand_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """
    grasp_quality in [0,1], computed in box frame using wrist positions.

    High when BOTH wrists are:
      - near the correct side face (signed) along between_axis
      - not near end caps along long_axis
      - within vertical band along up_axis
      - not inside the box AABB (proxy to prevent "cheating"/penetration)

    This is dense shaping for Phase-1 "get a usable lift".
    """
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    if getattr(cmd, "obj", None) is None:
        return torch.zeros(env.num_envs, device=env.device)

    body_ids = _get_body_indexes(cmd, body_names)
    hand_pos_w = cmd.robot_body_pos_w[:, body_ids, :]     # [N,H,3]
    hand_quat_w = cmd.robot_body_quat_w[:, body_ids, :]   # [N,H,4]

    if hand_offset_local != (0.0, 0.0, 0.0):
        hand_pos_w = _apply_point_offset_world(hand_pos_w, hand_quat_w, hand_offset_local)

    obj_pos_w = cmd.robot_object_pos_w                    # [N,3]
    obj_quat_w = cmd.robot_object_quat_w                  # [N,4]

    # Decide which face (+/- along between_axis) this robot should hug
    if auto_face_sign:
        anchor_rel_w = cmd.robot_anchor_pos_w - obj_pos_w                 # [N,3]
        anchor_rel_b = math_utils.quat_rotate_inverse(obj_quat_w, anchor_rel_w)  # [N,3]
        s = torch.sign(anchor_rel_b[:, between_axis])
        s = torch.where(s == 0, torch.ones_like(s), s)
    else:
        s = torch.full((env.num_envs,), float(face_sign), device=env.device, dtype=hand_pos_w.dtype)
    s = s.view(env.num_envs, 1)  # [N,1]

    # Transform wrists to box frame
    rel_w = hand_pos_w - obj_pos_w.unsqueeze(1)  # [N,H,3]
    N, H, _ = rel_w.shape
    rel_flat = rel_w.reshape(N * H, 3)
    q_flat = obj_quat_w.repeat_interleave(H, dim=0)
    rel_b = math_utils.quat_rotate_inverse(q_flat, rel_flat).view(N, H, 3)

    half_between = float(box_dims[between_axis]) * 0.5
    half_long = float(box_dims[long_axis]) * 0.5
    half_up = float(box_dims[up_axis]) * 0.5

    a = rel_b[..., between_axis]    # [N,H]
    l = rel_b[..., long_axis]
    z = rel_b[..., up_axis]

    # (1) distance to correct side face (signed): target = s * half_between
    dist_face = (a - s * half_between).abs()

    # (2) avoid end caps
    end_limit = max(half_long - float(end_margin), 1e-3)
    end_excess = torch.relu(l.abs() - end_limit)

    # (3) keep within vertical band around box center
    z_excess = torch.relu(z.abs() - float(z_band))

    # (4) inside-box proxy: if inside AABB, inside_depth>0
    half = torch.zeros((1, 1, 3), device=env.device, dtype=rel_b.dtype)
    half[..., between_axis] = half_between
    half[..., long_axis] = half_long
    half[..., up_axis] = half_up
    inside_depth = (half - float(inside_margin) - rel_b.abs()).clamp(min=0.0)  # [N,H,3]
    inside_amount = inside_depth.sum(dim=-1)                                   # [N,H]

    # Combine as soft scores per-hand, then average over hands
    s2 = max(float(std), 1e-6) ** 2
    r_hand = torch.exp(-(dist_face ** 2) / s2) \
           * torch.exp(-(end_excess ** 2) / s2) \
           * torch.exp(-(z_excess ** 2) / s2) \
           * torch.exp(-(inside_amount ** 2) / s2)

    q = r_hand.mean(dim=1)  # [N]
    return torch.clamp(q, 0.0, 1.0)


def gated_lift_height_by_pair_grasp_simple(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    # two robots' commands
    command_name_1: str,
    command_name_2: str,
    body_names: list[str],
    # height shaping
    height_thres: float = 0.32,
    fall_thres: float = 0.17,
    # gating
    q_min: float = 0.25,
    alpha: float = 2.0,
    # grasp params
    box_dims: tuple[float, float, float] = (0.69, 0.425, 0.34),
    between_axis: int = 1,
    long_axis: int = 0,
    up_axis: int = 2,
    end_margin: float = 0.12,
    z_band: float = 0.18,
    std: float = 0.10,
    inside_margin: float = 0.015,
    auto_face_sign: bool = True,
    hand_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """
    Lift reward that enforces the sequence:
      grasp first -> then lift

    r_height in [0,1]
    q_pair = min(q1, q2)
    soft_gate = clip((q_pair - q_min)/(1-q_min), 0, 1)
    r = r_height * soft_gate * (q_pair^alpha)
    """
    obj: RigidObject = env.scene[asset_cfg.name]
    z = obj.data.root_pos_w[:, 2]
    r_height = torch.clamp((z - fall_thres) / max(height_thres - fall_thres, 1e-6), 0.0, 1.0)

    q1 = grasp_quality_box_wrist_simple(
        env, command_name_1, body_names,
        box_dims=box_dims, between_axis=between_axis, long_axis=long_axis, up_axis=up_axis,
        end_margin=end_margin, z_band=z_band, std=std, inside_margin=inside_margin,
        auto_face_sign=auto_face_sign, hand_offset_local=hand_offset_local,
    )
    q2 = grasp_quality_box_wrist_simple(
        env, command_name_2, body_names,
        box_dims=box_dims, between_axis=between_axis, long_axis=long_axis, up_axis=up_axis,
        end_margin=end_margin, z_band=z_band, std=std, inside_margin=inside_margin,
        auto_face_sign=auto_face_sign, hand_offset_local=hand_offset_local,
    )
    q = torch.minimum(q1, q2)

    gate = torch.clamp((q - float(q_min)) / max(1.0 - float(q_min), 1e-6), 0.0, 1.0)
    r = r_height * gate * torch.pow(q.clamp_min(1e-6), float(alpha))
    return r

def grasp_quality_box_wrist_complex(
    env: "ManagerBasedRLEnv",
    command_name: str,
    body_names: list[str],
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
    face_sign: float = 1.0,
    hand_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_frame_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    if getattr(cmd, "obj", None) is None:
        return torch.zeros(env.num_envs, device=env.device)

    body_ids = _get_body_indexes(cmd, body_names)
    hand_pos_w = cmd.robot_body_pos_w[:, body_ids, :]
    hand_quat_w = cmd.robot_body_quat_w[:, body_ids, :]

    if hand_offset_local != (0.0, 0.0, 0.0):
        hand_pos_w = _apply_point_offset_world(hand_pos_w, hand_quat_w, hand_offset_local)

    obj_pos_w = _shift_object_frame_origin(
        cmd.robot_object_pos_w,
        cmd.robot_object_quat_w,
        object_frame_offset_local,
    )
    obj_quat_w = cmd.robot_object_quat_w

    # face sign: pick which side to hug based on anchor position in box frame
    if auto_face_sign:
        anchor_rel_w = cmd.robot_anchor_pos_w - obj_pos_w
        anchor_rel_b = math_utils.quat_rotate_inverse(obj_quat_w, anchor_rel_w)
        s = torch.sign(anchor_rel_b[:, between_axis])
        s = torch.where(s == 0, torch.ones_like(s), s)
    else:
        s = torch.full((env.num_envs,), float(face_sign), device=env.device, dtype=hand_pos_w.dtype)
    s = s.view(env.num_envs, 1)

    # wrists in box frame
    rel_w = hand_pos_w - obj_pos_w.unsqueeze(1)
    N, H, _ = rel_w.shape
    rel_flat = rel_w.reshape(N * H, 3)
    q_flat = obj_quat_w.repeat_interleave(H, dim=0)
    rel_b = math_utils.quat_rotate_inverse(q_flat, rel_flat).view(N, H, 3)

    half_between = float(box_dims[between_axis]) * 0.5
    half_long = float(box_dims[long_axis]) * 0.5
    half_up = float(box_dims[up_axis]) * 0.5

    a = rel_b[..., between_axis]
    l = rel_b[..., long_axis]
    z = rel_b[..., up_axis]

    # near correct side face (signed)
    dist_face = (a - s * half_between).abs()
    r_face = torch.exp(-(dist_face ** 2) / max(std_face, 1e-6) ** 2)

    # avoid end caps
    end_limit = max(half_long - float(end_margin), 1e-3)
    end_excess = torch.relu(l.abs() - end_limit)
    r_end = torch.exp(-(end_excess ** 2) / max(std_end, 1e-6) ** 2)

    # z band
    z_excess = torch.relu(z.abs() - float(z_band))
    r_z = torch.exp(-(z_excess ** 2) / max(std_z, 1e-6) ** 2)

    # same-face consistency: keep both wrists aligned along long axis
    if H >= 2:
        r_same = torch.exp(-((l[:, 0] - l[:, 1]) ** 2) / max(std_same_face, 1e-6) ** 2)
    else:
        r_same = torch.ones((env.num_envs,), device=env.device, dtype=rel_b.dtype)

    # inside-box proxy
    half = torch.zeros((1, 1, 3), device=env.device, dtype=rel_b.dtype)
    half[..., between_axis] = half_between
    half[..., long_axis] = half_long
    half[..., up_axis] = half_up
    inside_depth = (half - float(inside_margin) - rel_b.abs()).clamp(min=0.0)
    inside_amount = inside_depth.sum(dim=-1)
    r_inside = torch.exp(-(inside_amount ** 2) / max(std_inside, 1e-6) ** 2)

    r_hand = r_face * r_end * r_z * r_inside
    q = r_hand.mean(dim=1) * r_same
    return torch.clamp(q, 0.0, 1.0)


def pair_grasp_quality_min_complex(
    env: "ManagerBasedRLEnv",
    command_name_1: str,
    command_name_2: str,
    body_names: list[str],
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
    object_frame_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    q1 = grasp_quality_box_wrist_complex(
        env, command_name_1, body_names,
        box_dims=box_dims, between_axis=between_axis, long_axis=long_axis, up_axis=up_axis,
        end_margin=end_margin, std_face=std_face, std_end=std_end,
        z_band=z_band, std_z=std_z, std_same_face=std_same_face,
        inside_margin=inside_margin, std_inside=std_inside,
        auto_face_sign=auto_face_sign, hand_offset_local=hand_offset_local,
        object_frame_offset_local=object_frame_offset_local,
    )
    q2 = grasp_quality_box_wrist_complex(
        env, command_name_2, body_names,
        box_dims=box_dims, between_axis=between_axis, long_axis=long_axis, up_axis=up_axis,
        end_margin=end_margin, std_face=std_face, std_end=std_end,
        z_band=z_band, std_z=std_z, std_same_face=std_same_face,
        inside_margin=inside_margin, std_inside=std_inside,
        auto_face_sign=auto_face_sign, hand_offset_local=hand_offset_local,
        object_frame_offset_local=object_frame_offset_local,
    )
    return torch.minimum(q1, q2)


def gated_lift_height_by_pair_grasp_complex(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    command_name_1: str,
    command_name_2: str,
    body_names: list[str],
    height_thres: float = 0.32,
    fall_thres: float = 0.17,
    q_min: float = 0.25,
    alpha: float = 2.0,
    # grasp params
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
    r_height = torch.clamp((z - fall_thres) / max(height_thres - fall_thres, 1e-6), 0.0, 1.0)

    q = pair_grasp_quality_min_complex(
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
        object_frame_offset_local=object_frame_offset_local,
    )

    gate = torch.clamp((q - float(q_min)) / max(1.0 - float(q_min), 1e-6), 0.0, 1.0)
    return r_height * gate * torch.pow(q.clamp_min(1e-6), float(alpha))

def table_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    table_top_z: float,
    box_dims: tuple[float, float, float],
    target_clearance: float = 0.03,
    object_bottom_offset: float | None = None,
) -> torch.Tensor:
    """Reward lifting the tracked object just above a support plane.

    - center-rooted cuboid: leave object_bottom_offset=None, so bottom_z = root_z - 0.5 * box_h
    - rooted CAD asset (e.g. table root on bottom corner/foot): pass object_bottom_offset=0.0
    """
    obj: RigidObject = env.scene[asset_cfg.name]

    if object_bottom_offset is None:
        box_h = float(box_dims[2])
        bottom_z = obj.data.root_pos_w[:, 2] - 0.5 * box_h
    else:
        bottom_z = obj.data.root_pos_w[:, 2] + float(object_bottom_offset)

    clearance = bottom_z - float(table_top_z)
    r = clearance / max(float(target_clearance), 1e-6)
    return torch.clamp(r, 0.0, 1.0)

####################################################################
#长时序任务的奖励函数部分
def _phase_mask_from_ref(
    env: ManagerBasedRLEnv,
    command_name: str,
    split_step: int,
    phase: str = "before",
) -> torch.Tensor:
    """Return phase mask from reference command time_steps.

    phase == "before": t <= split_step
    phase == "after" : t >  split_step
    """
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    t = cmd.time_steps

    if phase == "before":
        return (t <= int(split_step)).float()
    elif phase == "after":
        return (t > int(split_step)).float()
    else:
        raise ValueError(f"Unsupported phase={phase}")


def phased_table_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    table_top_z: float,
    box_dims: tuple[float, float, float],
    target_clearance: float = 0.03,
    command_name: str = "motion",
    split_step: int = 195,
    phase: str = "before",
    object_bottom_offset: float | None = None,
) -> torch.Tensor:
    """Apply table_clearance_reward only in one phase."""
    base = table_clearance_reward(
        env=env,
        asset_cfg=asset_cfg,
        table_top_z=table_top_z,
        box_dims=box_dims,
        target_clearance=target_clearance,
        object_bottom_offset=object_bottom_offset,
    )
    mask = _phase_mask_from_ref(env, command_name=command_name, split_step=split_step, phase=phase)
    return base * mask


def object_ref_z_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.08,
) -> torch.Tensor:
    """Weakly track only the object z trajectory, not full 6D object trajectory."""
    cmd: MotionCommandWithObject = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "obj") or cmd.obj is None:
        return torch.zeros(env.num_envs, device=env.device)

    z_ref = cmd.object_pos_w[:, 2]
    z_sim = cmd.robot_object_pos_w[:, 2]
    err = torch.abs(z_ref - z_sim)
    return torch.exp(-err / max(float(std), 1e-6))


def phased_object_ref_z_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.08,
    split_step: int = 195,
    phase: str = "after",
) -> torch.Tensor:
    """Apply z-only object tracking only in one phase."""
    base = object_ref_z_reward(env=env, command_name=command_name, std=std)
    mask = _phase_mask_from_ref(env, command_name=command_name, split_step=split_step, phase=phase)
    return base * mask


def phased_object_wobble_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "motion",
    split_step: int = 195,
    phase: str = "after",
) -> torch.Tensor:
    """Apply wobble penalty only after lift phase."""
    base = object_ang_vel_l2(env=env, asset_cfg=asset_cfg)
    mask = _phase_mask_from_ref(env, command_name=command_name, split_step=split_step, phase=phase)
    return base * mask

##############################################################################################

def place_to_floor_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    box_dims: tuple[float, float, float],
    floor_z: float = 0.0,
    target_offset: float = 0.08,
    std: float = 0.10,
    object_bottom_offset: float | None = None,
) -> torch.Tensor:
    """Reward when the tracked object bottom approaches floor_z + target_offset."""
    obj: RigidObject = env.scene[asset_cfg.name]

    if object_bottom_offset is None:
        box_h = float(box_dims[2])
        bottom_z = obj.data.root_pos_w[:, 2] - 0.5 * box_h
    else:
        bottom_z = obj.data.root_pos_w[:, 2] + float(object_bottom_offset)

    target_bottom_z = float(floor_z) + float(target_offset)
    err = torch.abs(bottom_z - target_bottom_z)
    return torch.exp(-err / max(float(std), 1e-6))

##############################################################################################

def late_phase_mask(
    env: ManagerBasedRLEnv,
    command_name: str,
    split_step: int = 430,
) -> torch.Tensor:
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    t = cmd.time_steps
    return (t > int(split_step)).float()


def late_place_to_floor_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    box_dims: tuple[float, float, float],
    floor_z: float = 0.0,
    target_offset: float = 0.08,
    std: float = 0.10,
    command_name: str = "motion",
    split_step: int = 430,
    object_bottom_offset: float | None = None,
) -> torch.Tensor:
    base = place_to_floor_reward(
        env=env,
        asset_cfg=asset_cfg,
        box_dims=box_dims,
        floor_z=floor_z,
        target_offset=target_offset,
        std=std,
        object_bottom_offset=object_bottom_offset,
    )
    mask = late_phase_mask(env, command_name=command_name, split_step=split_step)
    return base * mask


def late_anchor_crouch_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    target_anchor_z: float = 0.68,
    std: float = 0.08,
    split_step: int = 430,
) -> torch.Tensor:
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    z = cmd.robot_anchor_pos_w[:, 2]
    err = torch.abs(z - float(target_anchor_z))
    base = torch.exp(-err / max(float(std), 1e-6))
    mask = late_phase_mask(env, command_name=command_name, split_step=split_step)
    return base * mask

# ======================================================================================
# Windowed / stage-aware wrappers for 3-stage box-carry training
# ======================================================================================

def _window_mask_from_ref(
    env: ManagerBasedRLEnv,
    command_name: str,
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    """Mask reference time steps in [start_step, end_step).

    If end_step is None, keep all time steps >= start_step.
    """
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    t = cmd.time_steps
    if end_step is None:
        mask = t >= int(start_step)
    else:
        mask = (t >= int(start_step)) & (t < int(end_step))
    return mask.float()


def windowed_table_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    table_top_z: float,
    box_dims: tuple[float, float, float],
    target_clearance: float = 0.03,
    command_name: str = "motion",
    start_step: int = 0,
    end_step: int | None = None,
    object_bottom_offset: float | None = None,
) -> torch.Tensor:
    base = table_clearance_reward(
        env=env,
        asset_cfg=asset_cfg,
        table_top_z=table_top_z,
        box_dims=box_dims,
        target_clearance=target_clearance,
        object_bottom_offset=object_bottom_offset,
    )
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask


def windowed_object_ref_z_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.08,
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    base = object_ref_z_reward(env=env, command_name=command_name, std=std)
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask


def windowed_object_wobble_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "motion",
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    base = object_ang_vel_l2(env=env, asset_cfg=asset_cfg)
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask


def windowed_motion_object_position_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.25,
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    base = motion_object_position_error_exp(env=env, command_name=command_name, std=std)
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask


def windowed_motion_object_orientation_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.35,
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    base = motion_object_orientation_error_exp(env=env, command_name=command_name, std=std)
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask


def windowed_pair_grasp_quality_min_complex(
    env: "ManagerBasedRLEnv",
    command_name_1: str,
    command_name_2: str,
    body_names: list[str],
    box_dims: tuple[float, float, float],
    between_axis: int = 1,
    long_axis: int = 0,
    up_axis: int = 2,
    end_margin: float = 0.12,
    std_face: float = 0.16,
    std_end: float = 0.16,
    z_band: float = 0.18,
    std_z: float = 0.18,
    std_same_face: float = 0.20,
    inside_margin: float = 0.015,
    std_inside: float = 0.12,
    auto_face_sign: bool = True,
    hand_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_frame_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
    start_step: int = 0,
    end_step: int | None = None,
) -> torch.Tensor:
    base = pair_grasp_quality_min_complex(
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
        object_frame_offset_local=object_frame_offset_local,
    )
    mask = _window_mask_from_ref(env, command_name=command_name_1, start_step=start_step, end_step=end_step)
    return base * mask


def windowed_place_to_floor_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    box_dims: tuple[float, float, float],
    floor_z: float = 0.0,
    target_offset: float = 0.0,
    std: float = 0.08,
    command_name: str = "motion",
    start_step: int = 0,
    end_step: int | None = None,
    object_bottom_offset: float | None = None,
) -> torch.Tensor:
    base = place_to_floor_reward(
        env=env,
        asset_cfg=asset_cfg,
        box_dims=box_dims,
        floor_z=floor_z,
        target_offset=target_offset,
        std=std,
        object_bottom_offset=object_bottom_offset,
    )
    mask = _window_mask_from_ref(env, command_name=command_name, start_step=start_step, end_step=end_step)
    return base * mask