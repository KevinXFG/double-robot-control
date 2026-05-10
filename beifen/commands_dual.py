from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.markers import VisualizationMarkersCfg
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
    """Loads motion npz. Object arrays are optional; if missing, they default to zeros/identity."""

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

        # ---- object (optional) ----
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

    # ---- object properties ----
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
        self.metrics: dict[str, torch.Tensor] = {}

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body)

        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )

        self.motion = MotionLoader(self.cfg.motion_file, self.body_indexes, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Buffers to keep two robots synchronized when cfg.sync_with is set
        self._last_root_pos_delta = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_root_ori_delta = torch.zeros((self.num_envs, 4), device=self.device)
        self._last_root_ori_delta[:, 0] = 1.0
        self._last_root_lin_vel_delta = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_root_ang_vel_delta = torch.zeros((self.num_envs, 3), device=self.device)

        # Relative reference buffers (world -> robot anchor yaw aligned)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # Metrics
        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)

    # ---------------------------------------------------------------------
    # Reference motion getters
    # ---------------------------------------------------------------------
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

    # ---------------------------------------------------------------------
    # Sim robot getters
    # ---------------------------------------------------------------------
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

    # ---------------------------------------------------------------------
    # Core hooks
    # ---------------------------------------------------------------------
    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(dim=-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(dim=-1)

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def reset(self, env_ids=None):
        parent_metrics = super().reset(env_ids)

        if env_ids is None or env_ids == slice(None):
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device)

        self._resample_command(env_ids)
        self._update_metrics()

        if parent_metrics is None:
            parent_metrics = {}
        parent_metrics.update(self.metrics)
        return parent_metrics

    def _resample_command(self, env_ids: Sequence[int]):
        """Reset/resample motion and write robot state to sim.

        If cfg.sync_with is set, this command shares the leader's time_steps and randomization deltas.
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

        # Time step
        if leader is None:
            self.time_steps[env_ids] = 0
        else:
            self.time_steps[env_ids] = torch.remainder(leader.time_steps[env_ids], self.motion.time_step_total)

        # Reference root
        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        # Pose randomization (shared)
        if leader is None or not hasattr(leader, "_last_root_pos_delta"):
            range_list = [self.cfg.pose_range.get(k, (0.0, 0.0)) for k in ["x", "y", "z", "roll", "pitch", "yaw"]]
            ranges = torch.tensor(range_list, device=self.device)
            rand = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
            delta_pos = rand[:, 0:3]
            delta_ori = quat_from_euler_xyz(rand[:, 3], rand[:, 4], rand[:, 5])
            self._last_root_pos_delta[env_ids] = delta_pos
            self._last_root_ori_delta[env_ids] = delta_ori
        else:
            delta_pos = leader._last_root_pos_delta[env_ids]
            delta_ori = leader._last_root_ori_delta[env_ids]
            self._last_root_pos_delta[env_ids] = delta_pos
            self._last_root_ori_delta[env_ids] = delta_ori

        root_pos[env_ids] += delta_pos
        root_ori[env_ids] = quat_mul(delta_ori, root_ori[env_ids])

        # Velocity randomization (shared)
        if leader is None or not hasattr(leader, "_last_root_lin_vel_delta"):
            range_list = [self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in ["x", "y", "z", "roll", "pitch", "yaw"]]
            ranges = torch.tensor(range_list, device=self.device)
            rand = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
            delta_lin = rand[:, :3]
            delta_ang = rand[:, 3:]
            self._last_root_lin_vel_delta[env_ids] = delta_lin
            self._last_root_ang_vel_delta[env_ids] = delta_ang
        else:
            delta_lin = leader._last_root_lin_vel_delta[env_ids]
            delta_ang = leader._last_root_ang_vel_delta[env_ids]
            self._last_root_lin_vel_delta[env_ids] = delta_lin
            self._last_root_ang_vel_delta[env_ids] = delta_ang

        root_lin_vel[env_ids] += delta_lin
        root_ang_vel[env_ids] += delta_ang

        # Joint state
        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(joint_pos[env_ids], soft_limits[:, :, 0], soft_limits[:, :, 1])

        # Write to sim
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )

    # ---------------- IMPORTANT FIX ----------------
    # This MUST be a method of the class, otherwise MotionCommand remains abstract.
    def _update_command(self):
        # advance motion
        self.time_steps += 1
        env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        if env_ids.numel() > 0:
            self._resample_command(env_ids)

        # Build "relative" reference (align ref anchor to robot anchor yaw)
        anchor_pos_w_rep = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_rep = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_rep = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_rep = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_rep
        # keep z from reference anchor (avoid drifting height when sync)
        delta_pos_w[..., 2] = anchor_pos_w_rep[..., 2]

        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_rep, quat_inv(anchor_quat_w_rep)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_rep)

        self._update_metrics()


@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type: type = MotionCommand
    asset_name: str = MISSING
    # If set, sync time_steps and randomization deltas with another command term
    sync_with: str | None = None

    motion_file: str = MISSING
    anchor_body: str = MISSING
    body_names: list[str] = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    joint_position_range: tuple[float, float] = (-0.1, 0.1)

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)


# =========================
# With object tracking
# =========================
class MotionCommandWithObject(MotionCommand):
    cfg: "MotionCommandWithObjectCfg"

    def __init__(self, cfg: "MotionCommandWithObjectCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.obj: RigidObject | None = None
        if getattr(cfg, "track_object", False):
            try:
                self.obj = env.scene[cfg.object_asset_name]
            except Exception:
                self.obj = None

        self.metrics["error_object_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_object_rot"] = torch.zeros(self.num_envs, device=self.device)

    # ref object (from motion)
    @property
    def object_pos_w(self) -> torch.Tensor:
        """Reference object position in world.

        IMPORTANT:
        - We apply the SAME reset pose randomization (delta_pos/delta_ori) as the robot root,
          otherwise the box will not stay between the two robots after reset.
        - We also clamp Z so the reference stays physically feasible w.r.t. the ground.
        """

        # Raw reference (already in world + env_origin)
        ref_obj = self.motion.object_pos_w[self.time_steps] + self._env.scene.env_origins  # [N,3]
        ref_root = self.body_pos_w[:, 0]  # [N,3]  (reference root at current timestep)

        # Apply the same reset delta used for robot root
        dp = self._last_root_pos_delta
        dq = self._last_root_ori_delta
        obj_pos = (ref_root + dp) + quat_apply(dq, ref_obj - ref_root)

        # Clamp to ground using the actual spawned box height (fallback to 0.34/2)
        obj_pos = obj_pos.clone()
        ground_z = self._env.scene.env_origins[:, 2]
        half_h = 0.17
        try:
            if self.obj is not None:
                size = getattr(getattr(self.obj.cfg, "spawn", None), "size", None)
                if size is not None:
                    half_h = float(size[2]) * 0.5
        except Exception:
            pass

        obj_pos[:, 2] = torch.maximum(obj_pos[:, 2], ground_z + half_h + 1e-3)
        return obj_pos

    @property
    def object_quat_w(self) -> torch.Tensor:
        # Apply the same reset orientation delta as the robot root.
        dq = self._last_root_ori_delta
        return quat_mul(dq, self.motion.object_quat_w[self.time_steps])

    # sim object
    @property
    def robot_object_pos_w(self) -> torch.Tensor:
        assert self.obj is not None
        return self.obj.data.root_pos_w

    @property
    def robot_object_quat_w(self) -> torch.Tensor:
        assert self.obj is not None
        return self.obj.data.root_quat_w

    def _update_metrics(self):
        super()._update_metrics()
        if self.cfg.track_object and (self.obj is not None):
            self.metrics["error_object_pos"] = torch.norm(self.object_pos_w - self.robot_object_pos_w, dim=-1)
            self.metrics["error_object_rot"] = quat_error_magnitude(self.object_quat_w, self.robot_object_quat_w)

    def _resample_command(self, env_ids: Sequence[int]):
        # 1) reset robot like base
        super()._resample_command(env_ids)

        if (not self.cfg.track_object) or (self.obj is None) or len(env_ids) == 0:
            return

        # 2) set object to the *aligned* reference at current (resampled) time_step
        obj_pos = self.object_pos_w[env_ids]
        obj_quat = self.object_quat_w[env_ids]

        # 3) write pose
        self.obj.write_root_pose_to_sim(torch.cat([obj_pos, obj_quat], dim=-1), env_ids=env_ids)

        # 4) set velocity to aligned reference (helps reduce depenetration impulses)
        dq = self._last_root_ori_delta[env_ids]
        v_lin = quat_apply(dq, self.motion.object_lin_vel_w[self.time_steps[env_ids]])
        v_ang = quat_apply(dq, self.motion.object_ang_vel_w[self.time_steps[env_ids]])
        self.obj.write_root_velocity_to_sim(torch.cat([v_lin, v_ang], dim=-1), env_ids=env_ids)


@configclass
class MotionCommandWithObjectCfg(MotionCommandCfg):
    class_type: type = MotionCommandWithObject
    object_asset_name: str = "box"
    track_object: bool = True