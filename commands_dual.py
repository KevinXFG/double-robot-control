from __future__ import annotations

import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionLoader:
    def __init__(self, motion_file: str, body_indexes: Sequence[int], device: str = "cpu"):
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file)

        # ---- fps / dt ----
        self.fps = float(data["fps"]) if "fps" in data else 30.0
        self.dt = 1.0 / self.fps

        # ---- robot ----
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)

        # ---- NEW: object (optional) ----
        T = self.joint_pos.shape[0]
        if "object_pos_w" in data:
            self._object_pos_w = torch.tensor(data["object_pos_w"], dtype=torch.float32, device=device)
        else:
            self._object_pos_w = torch.zeros((T, 3), dtype=torch.float32, device=device)

        if "object_quat_w" in data:
            self._object_quat_w = torch.tensor(data["object_quat_w"], dtype=torch.float32, device=device)
        else:
            self._object_quat_w = torch.zeros((T, 4), dtype=torch.float32, device=device)
            self._object_quat_w[:, 0] = 1.0

        if "object_lin_vel_w" in data:
            self._object_lin_vel_w = torch.tensor(data["object_lin_vel_w"], dtype=torch.float32, device=device)
        else:
            self._object_lin_vel_w = torch.zeros((T, 3), dtype=torch.float32, device=device)

        if "object_ang_vel_w" in data:
            self._object_ang_vel_w = torch.tensor(data["object_ang_vel_w"], dtype=torch.float32, device=device)
        else:
            self._object_ang_vel_w = torch.zeros((T, 3), dtype=torch.float32, device=device)

        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]

    # ---- robot properties ----
    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]

    # ---- NEW object properties ----
    @property
    def object_pos_w(self) -> torch.Tensor:
        return self._object_pos_w

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self._object_quat_w

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self._object_lin_vel_w

    @property
    def object_ang_vel_w(self) -> torch.Tensor:
        return self._object_ang_vel_w


class MotionCommand(CommandTerm):
    cfg: "MotionCommandCfg"

    def __init__(self, cfg: "MotionCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.metrics = {}  # 确保 metrics 被初始化为一个字典

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        self.motion = MotionLoader(self.cfg.motion_file, self.body_indexes, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Buffers for root randomization deltas (used to keep multiple robots synchronized)
        self._last_root_pos_delta = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_root_ori_delta = torch.zeros((self.num_envs, 4), device=self.device)
        self._last_root_ori_delta[:, 0] = 1.0
        self._last_root_lin_vel_delta = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_root_ang_vel_delta = torch.zeros((self.num_envs, 3), device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    # ---- sim robot ----
    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    def _update_metrics(self):
        if self.metrics is None:
            self.metrics = {}
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(dim=-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(dim=-1)

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(dim=-1)
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(dim=-1)

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def reset(self, env_ids=None):
        """Episode reset hook: force resample so robot/object go back to start.
        Must return metrics dict for CommandManager.
        """
        parent_metrics = super().reset(env_ids)  # 可能是 dict，也可能 None

        if env_ids is None or env_ids == slice(None):
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device)

        self._resample_command(env_ids)

        # 刷新一次 metrics（否则还是旧值）
        self._update_metrics()

        # 合并并返回
        if parent_metrics is None:
            parent_metrics = {}
        parent_metrics.update(self.metrics)
        return parent_metrics
    
    def _resample_command(self, env_ids: Sequence[int]):
        """Reset/resample the reference motion and write the corresponding state into sim.

        If cfg.sync_with is set, we will:
        - use the leader command's time_steps (so both robots are on the same motion frame)
        - reuse the leader's root randomization deltas (so both robots share the same global offset)
        """
        if len(env_ids) == 0:
            return

        # Leader command (optional)
        leader = None
        sync_with = getattr(self.cfg, "sync_with", None)
        if sync_with is not None:
            try:
                leader = self._env.command_manager.get_term(sync_with)
            except Exception:
                leader = None

        # ---- time step (by design we reset to start; keep option to sync to leader) ----
        if leader is None:
            self.time_steps[env_ids] = 0
        else:
            # keep within bounds even if leader has longer motion
            self.time_steps[env_ids] = torch.remainder(leader.time_steps[env_ids], self.motion.time_step_total)

        # ---- reference root state from motion ----
        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        # ---- pose randomization (shared across robots if syncing) ----
        if leader is None or not hasattr(leader, "_last_root_pos_delta"):
            range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)

            delta_pos = rand_samples[:, 0:3]
            delta_ori = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])

            # store
            self._last_root_pos_delta[env_ids] = delta_pos
            self._last_root_ori_delta[env_ids] = delta_ori
        else:
            delta_pos = leader._last_root_pos_delta[env_ids]
            delta_ori = leader._last_root_ori_delta[env_ids]
            # mirror leader deltas for completeness
            self._last_root_pos_delta[env_ids] = delta_pos
            self._last_root_ori_delta[env_ids] = delta_ori

        root_pos[env_ids] += delta_pos
        root_ori[env_ids] = quat_mul(delta_ori, root_ori[env_ids])

        # ---- velocity randomization (shared across robots if syncing) ----
        if leader is None or not hasattr(leader, "_last_root_lin_vel_delta"):
            range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)

            delta_lin = rand_samples[:, :3]
            delta_ang = rand_samples[:, 3:]

            self._last_root_lin_vel_delta[env_ids] = delta_lin
            self._last_root_ang_vel_delta[env_ids] = delta_ang
        else:
            delta_lin = leader._last_root_lin_vel_delta[env_ids]
            delta_ang = leader._last_root_ang_vel_delta[env_ids]
            self._last_root_lin_vel_delta[env_ids] = delta_lin
            self._last_root_ang_vel_delta[env_ids] = delta_ang

        root_lin_vel[env_ids] += delta_lin
        root_ang_vel[env_ids] += delta_ang

        # ---- joint state ----
        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )

        # ---- write to sim ----
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )

    def _update_command(self):
        self.time_steps += 1
        env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        self._resample_command(env_ids)

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        # update metrics for logging
        self._update_metrics()

@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type: type = MotionCommand
    asset_name: str = MISSING
    # Optional: if set, this command will sync its time_steps and root randomization deltas with another command term.
    sync_with: str | None = None
    motion_file: str = MISSING
    anchor_body: str = MISSING
    body_names: list[str] = MISSING
    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)
    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)


# ===========================
# NEW: with object tracking
# ===========================
class MotionCommandWithObject(MotionCommand):
    cfg: "MotionCommandWithObjectCfg"  # forward ref OK

    def __init__(self, cfg: "MotionCommandWithObjectCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Only require the object asset if we actually track it.
        self.obj: RigidObject | None = None
        if cfg.track_object:
            self.obj = env.scene[cfg.object_asset_name]

        self.metrics["error_object_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_object_rot"] = torch.zeros(self.num_envs, device=self.device)

    # ref object (from motion)
    @property
    def object_pos_w(self) -> torch.Tensor:
        return self.motion.object_pos_w[self.time_steps] + self._env.scene.env_origins

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self.motion.object_quat_w[self.time_steps]

    # sim object
    @property
    def robot_object_pos_w(self) -> torch.Tensor:
        if self.obj is None:
            return torch.zeros((self.num_envs, 3), device=self.device)
        return self.obj.data.root_pos_w

    @property
    def robot_object_quat_w(self) -> torch.Tensor:
        if self.obj is None:
            q = torch.zeros((self.num_envs, 4), device=self.device)
            q[:, 0] = 1.0
            return q
        return self.obj.data.root_quat_w

    def _update_metrics(self):
        super()._update_metrics()
        if self.cfg.track_object:
            self.metrics["error_object_pos"] = torch.norm(self.object_pos_w - self.robot_object_pos_w, dim=-1)
            self.metrics["error_object_rot"] = quat_error_magnitude(self.object_quat_w, self.robot_object_quat_w)

    def _resample_command(self, env_ids: Sequence[int]):
        # 1) 先按照原来的方式重置机器人（root + joint）
        super()._resample_command(env_ids)

        if (not self.cfg.track_object) or (self.obj is None) or len(env_ids) == 0:
            return

        # 2) 直接把箱子放到数据集给的位置 / 姿态（第 0 帧）
        #    注意：self.time_steps[env_ids] 现在是 0
        obj_pos_ref = (
            self.motion.object_pos_w[self.time_steps[env_ids]]
            + self._env.scene.env_origins[env_ids]
        )
        obj_quat_ref = self.motion.object_quat_w[self.time_steps[env_ids]]

        obj_pos = obj_pos_ref.clone()
        
        # EXTRA_YAW = -0.6  # 举例：再绕 z 轴减 0.6 rad (~34°)，你可以自己慢慢调

        # extra_yaw_quat = quat_from_euler_xyz(
        #     torch.zeros(len(env_ids), device=self.device),
        #     torch.zeros(len(env_ids), device=self.device),
        #     torch.full((len(env_ids),), EXTRA_YAW, device=self.device),
        # )

        obj_quat = obj_quat_ref.clone()

        # 3) 防止“插地”，给 z 做一个最小高度的限制
        env_origins = self._env.scene.env_origins[env_ids]
        ground_z = env_origins[:, 2]

        # 盒子高度 0.408 => 半高 0.204（你在 scene 里是这么配的）:contentReference[oaicite:1]{index=1}
        box_half_height = 0.3 * 0.5
        min_z = ground_z + box_half_height + 1e-3
        obj_pos[..., 2] = torch.maximum(obj_pos[..., 2], min_z)

        # 4) 写回仿真 & 把速度清零，避免一上来就弹
        zero_vel = torch.zeros((len(env_ids), 6), device=self.device)
        self.obj.write_root_pose_to_sim(
            torch.cat([obj_pos, obj_quat], dim=-1), env_ids=env_ids
        )
        self.obj.write_root_velocity_to_sim(zero_vel, env_ids=env_ids)




@configclass
class MotionCommandWithObjectCfg(MotionCommandCfg):
    # 关键：这里直接给正确的 class_type
    class_type: type = MotionCommandWithObject
    object_asset_name: str = "box"
    track_object: bool = False
