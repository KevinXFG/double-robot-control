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

        # Continuous motion phase (float), used to step at env_dt / motion_dt rate
        self._phase = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        # Clip-end flag (True once the motion reaches the last frame index)
        self.clip_ended = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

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


        # Target (aligned) anchor buffers used for metrics/rewards
        self._anchor_pos_w_target = torch.zeros((self.num_envs, 3), device=self.device)
        self._anchor_quat_w_target = torch.zeros((self.num_envs, 4), device=self.device)
        self._anchor_quat_w_target[:, 0] = 1.0
        self._anchor_lin_vel_w_target = torch.zeros((self.num_envs, 3), device=self.device)
        self._anchor_ang_vel_w_target = torch.zeros((self.num_envs, 3), device=self.device)

        # Metrics
        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["clip_ended"] = torch.zeros(self.num_envs, device=self.device)

    # ---------------------------------------------------------------------
    # Reference motion getters
    # ---------------------------------------------------------------------
    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def clip_end(self) -> torch.Tensor:
        """Boolean per-env: True if motion reached its last frame index."""
        return self.clip_ended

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
        # Prefer aligned targets computed in _update_command
        anchor_pos = getattr(self, "_anchor_pos_w_target", self.anchor_pos_w)
        anchor_quat = getattr(self, "_anchor_quat_w_target", self.anchor_quat_w)
        anchor_lin = getattr(self, "_anchor_lin_vel_w_target", self.anchor_lin_vel_w)
        anchor_ang = getattr(self, "_anchor_ang_vel_w_target", self.anchor_ang_vel_w)

        self.metrics["error_anchor_pos"] = torch.norm(anchor_pos - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(anchor_quat, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(anchor_lin - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(anchor_ang - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(dim=-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(dim=-1)

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

        if "clip_ended" in self.metrics:
            self.metrics["clip_ended"] = self.clip_ended.to(dtype=torch.float32)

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
            # Allow subclasses (e.g., object-carry) to force a particular start frame on reset.
            forced = getattr(self, "_forced_time_steps", None)
            if forced is None:
                self.time_steps[env_ids] = 0
            else:
                if torch.is_tensor(forced):
                    self.time_steps[env_ids] = forced[env_ids]
                else:
                    self.time_steps[env_ids] = int(forced)
        else:
            self.time_steps[env_ids] = torch.remainder(leader.time_steps[env_ids], self.motion.time_step_total)


        # Keep phase consistent with time_steps (important for fractional stepping)
        self._phase[env_ids] = self.time_steps[env_ids].to(dtype=torch.float32)
        # reset clip-end flag
        self.clip_ended[env_ids] = False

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
        """Advance motion with correct timing and build tracking targets.

        - phase stepping: plays motion at the dataset fps under a different env dt
        - world alignment (root_delta): preserves reference translation (enables walking)
        - clip_end: sets self.clip_ended when reaching the last frame index (use in terminations)
        """
        sync_with = getattr(self.cfg, "sync_with", None)
        align_mode = getattr(self.cfg, "align_mode", "root_delta")  # "root_delta" | "robot_anchor_yaw"
        end_on_clip_end = bool(getattr(self.cfg, "end_on_clip_end", True))

        # 1) Time stepping / sync
        if sync_with is not None:
            # follower: hard sync to leader
            try:
                leader = self._env.command_manager.get_term(sync_with)
                self.time_steps[:] = leader.time_steps
                if hasattr(leader, "_phase"):
                    self._phase[:] = leader._phase
                if hasattr(leader, "clip_ended"):
                    self.clip_ended[:] = leader.clip_ended
            except Exception:
                pass
        else:
            step = float(self._env.step_dt) / float(self.motion.dt)  # e.g. 0.02 / (1/30) ~= 0.6
            self._phase += step
            t = torch.floor(self._phase).to(dtype=torch.long)
            self.time_steps[:] = torch.clamp(t, 0, self.motion.time_step_total - 1)

            if end_on_clip_end:
                self.clip_ended[:] = self.time_steps >= (self.motion.time_step_total - 1)
            else:
                # optional loop
                wrap_ids = torch.where(t >= self.motion.time_step_total)[0]
                if wrap_ids.numel() > 0:
                    self._phase[wrap_ids] = 0.0
                    self.time_steps[wrap_ids] = 0
                    self.clip_ended[wrap_ids] = False

        # 2) Build targets
        if align_mode == "root_delta":
            ref_pos = self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]  # [N,B,3]
            ref_quat = self.motion.body_quat_w[self.time_steps]  # [N,B,4]
            ref_lin = self.motion.body_lin_vel_w[self.time_steps]  # [N,B,3]
            ref_ang = self.motion.body_ang_vel_w[self.time_steps]  # [N,B,3]

            ref_root = ref_pos[:, 0, :]  # [N,3]
            dp = self._last_root_pos_delta  # [N,3]
            dq = self._last_root_ori_delta  # [N,4]
            dv = self._last_root_lin_vel_delta  # [N,3]
            dw = self._last_root_ang_vel_delta  # [N,3]

            dq_rep = dq[:, None, :].expand(-1, ref_pos.shape[1], -1)  # [N,B,4]
            self.body_pos_relative_w = (ref_root + dp)[:, None, :] + quat_apply(dq_rep, ref_pos - ref_root[:, None, :])
            self.body_quat_relative_w = quat_mul(dq_rep, ref_quat)

            self._anchor_pos_w_target = self.body_pos_relative_w[:, self.motion_anchor_body_index, :]
            self._anchor_quat_w_target = self.body_quat_relative_w[:, self.motion_anchor_body_index, :]
            self._anchor_lin_vel_w_target = quat_apply(dq, ref_lin[:, self.motion_anchor_body_index, :]) + dv
            self._anchor_ang_vel_w_target = quat_apply(dq, ref_ang[:, self.motion_anchor_body_index, :]) + dw

        else:
            anchor_pos_w_rep = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
            anchor_quat_w_rep = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
            robot_anchor_pos_w_rep = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
            robot_anchor_quat_w_rep = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

            delta_pos_w = robot_anchor_pos_w_rep
            delta_pos_w[..., 2] = anchor_pos_w_rep[..., 2]
            delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_rep, quat_inv(anchor_quat_w_rep)))

            self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
            self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_rep)

            self._anchor_pos_w_target = self.body_pos_relative_w[:, self.motion_anchor_body_index, :]
            self._anchor_quat_w_target = self.body_quat_relative_w[:, self.motion_anchor_body_index, :]
            self._anchor_lin_vel_w_target = self.anchor_lin_vel_w
            self._anchor_ang_vel_w_target = self.anchor_ang_vel_w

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

        self.table = None
        if bool(getattr(cfg, "place_table_on_reset", False)):
            table_asset_name = getattr(cfg, "table_asset_name", None)
            if table_asset_name:
                try:
                    self.table = env.scene[table_asset_name]
                except Exception:
                    self.table = None

        self.metrics["error_object_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_object_rot"] = torch.zeros(self.num_envs, device=self.device)

    def _compute_preferred_start_step(
        self,
        tol_z: float = 0.03,
        tol_xy: float | None = 0.25,
        tol: float | None = None,
        **_,
    ) -> int:
        """Pick a reset start frame where the tracked object is (near) the support plane and as centered between the pair as possible.

        - tol_z: how close to the minimum Z in the clip counts as 'on ground'
        - tol_xy: (optional) max distance to the midpoint between robot roots (in dataset/world)
        """
        obj = self.motion.object_pos_w  # [T,3] from dataset
        if obj.numel() == 0:
            return 0
        # If object track is missing (all zeros), just start at 0.
        if (obj.abs().sum() < 1e-6).item():
            return 0

        if tol is not None:
            tol_z = float(tol)

        z = obj[:, 2]
        z0 = torch.min(z)
        valid = z <= (z0 + float(tol_z))
        valid_idx = torch.where(valid)[0]
        if valid_idx.numel() == 0:
            return int(torch.argmin(z).item())

        # Default score: prefer lower Z (more grounded)
        best = valid_idx[0]
        best_score = float("inf")

        # If we can access the other robot's motion, prefer centered frames.
        other = None
        try:
            other = self._env.command_manager.get_term("motion2")
        except Exception:
            other = None

        if other is not None and hasattr(other, "motion"):
            T = min(obj.shape[0], other.motion.body_pos_w.shape[0], self.motion.body_pos_w.shape[0])
            obj_xy = obj[:T, :2]
            root1_xy = self.motion.body_pos_w[:T, 0, :2]
            root2_xy = other.motion.body_pos_w[:T, 0, :2]
            mid_xy = 0.5 * (root1_xy + root2_xy)
            dist = torch.norm(obj_xy - mid_xy, dim=-1)

            cand = valid_idx[valid_idx < T]
            if cand.numel() > 0:
                if tol_xy is not None:
                    cand2 = cand[dist[cand] <= float(tol_xy)]
                    if cand2.numel() > 0:
                        cand = cand2
                # score = dist to midpoint (primary) + small z term (secondary)
                score = dist[cand] + 0.01 * (z[cand] - z0).abs()
                best = cand[torch.argmin(score)]
                return int(best.item())

        # Fallback: choose the first grounded frame
        return int(best.item())

    # ---------------------------------------------------------------------
    # Reference object getters (aligned with root randomization)
    # ---------------------------------------------------------------------
    @property
    def object_pos_w(self) -> torch.Tensor:
        """Reference object position in world aligned with the same reset delta as the robot root."""
        ref_obj = self.motion.object_pos_w[self.time_steps] + self._env.scene.env_origins  # [N,3]
        ref_root = self.body_pos_w[:, 0]  # [N,3]
        dp = self._last_root_pos_delta
        dq = self._last_root_ori_delta
        obj_pos = (ref_root + dp) + quat_apply(dq, ref_obj - ref_root)

        # Optional constant local-frame position correction for rooted CAD assets.
        # Typical use: rotate a rooted table about its semantic tabletop center and then
        # compensate the root translation so the tabletop stays centered between the robots.
        p_off = getattr(self.cfg, "object_pos_offset_local", None)
        if p_off is not None:
            p_off = torch.tensor(p_off, dtype=ref_obj.dtype, device=ref_obj.device).unsqueeze(0).repeat(ref_obj.shape[0], 1)
            q_ref = self.motion.object_quat_w[self.time_steps]
            q_world = quat_mul(dq, q_ref)
            obj_pos = obj_pos + quat_apply(q_world, p_off)

        # Clamp to ground/support plane.
        #
        # For center-rooted cuboids, the old behavior was: min_z = ground + half_height.
        # For rooted CAD assets such as tables whose root is on a floor-contact corner/foot,
        # use cfg.object_root_height_on_ground = 0.0 so the root stays on the support plane.
        obj_pos = obj_pos.clone()
        ground_z = self._env.scene.env_origins[:, 2]

        min_root_z = getattr(self.cfg, "object_root_height_on_ground", None)
        if min_root_z is None:
            half_h = 0.17
            try:
                if self.obj is not None:
                    size = getattr(getattr(self.obj.cfg, "spawn", None), "size", None)
                    if size is not None:
                        half_h = float(size[2]) * 0.5
            except Exception:
                pass
            min_root_z = half_h

        obj_pos[:, 2] = torch.maximum(obj_pos[:, 2], ground_z + float(min_root_z) + 1e-3)
        return obj_pos

    @property
    def object_quat_w(self) -> torch.Tensor:
        dq = self._last_root_ori_delta
        q_ref = self.motion.object_quat_w[self.time_steps]

        # Constant correction from dataset object frame -> USD asset local frame.
        q_asset = getattr(self.cfg, "object_rot_offset_local", None)
        if q_asset is not None:
            q_asset = torch.tensor(q_asset, dtype=q_ref.dtype, device=q_ref.device).unsqueeze(0).repeat(q_ref.shape[0], 1)
            q_ref = quat_mul(q_ref, q_asset)

        return quat_mul(dq, q_ref)

    # ---------------------------------------------------------------------
    # Sim object getters
    # ---------------------------------------------------------------------
    @property
    def robot_object_pos_w(self) -> torch.Tensor:
        # stage-2: real tracked object in the scene
        if self.obj is not None:
            return self.obj.data.root_pos_w
        # stage-1: no real object, keep the observation slot with the aligned reference object
        return self.object_pos_w

    @property
    def robot_object_quat_w(self) -> torch.Tensor:
        if self.obj is not None:
            return self.obj.data.root_quat_w
        return self.object_quat_w

    @property
    def robot_object_lin_vel_w(self) -> torch.Tensor:
        if self.obj is not None:
            return self.obj.data.root_lin_vel_w

        dq = self._last_root_ori_delta
        dv = self._last_root_lin_vel_delta
        v_ref = quat_apply(dq, self.motion.object_lin_vel_w[self.time_steps]) + dv
        return v_ref

    @property
    def robot_object_ang_vel_w(self) -> torch.Tensor:
        if self.obj is not None:
            return self.obj.data.root_ang_vel_w

        dq = self._last_root_ori_delta
        dw = self._last_root_ang_vel_delta
        w_ref = quat_apply(dq, self.motion.object_ang_vel_w[self.time_steps]) + dw
        return w_ref

    # ---------------------------------------------------------------------
    def _update_metrics(self):
        super()._update_metrics()
        if self.cfg.track_object and (self.obj is not None):
            self.metrics["error_object_pos"] = torch.norm(self.object_pos_w - self.robot_object_pos_w, dim=-1)
            self.metrics["error_object_rot"] = quat_error_magnitude(self.object_quat_w, self.robot_object_quat_w)

    def _resample_command(self, env_ids: Sequence[int]):
        # 0) Optional: choose a better start frame (leader only)
        if getattr(self.cfg, "sync_with", None) is None and self.cfg.track_object and (self.obj is not None):
            preferred = int(getattr(self.cfg, "preferred_start_step", 0))
            prefer_auto = bool(getattr(self.cfg, "prefer_ground_centered_start", False))

            if preferred >= 0:
                self._forced_time_steps = preferred
            elif prefer_auto:
                if not hasattr(self, "_preferred_start_step"):
                    # backward compatible: allow cfg.z_tol / cfg.xy_tol
                    tol_z = getattr(self.cfg, "z_tol", None)
                    if tol_z is None:
                        tol_z = float(getattr(self.cfg, "preferred_start_ground_z_tol", 0.03))
                    tol_xy = getattr(self.cfg, "xy_tol", 0.25)
                    self._preferred_start_step = self._compute_preferred_start_step(tol_z=float(tol_z), tol_xy=tol_xy)
                self._forced_time_steps = int(self._preferred_start_step)

        # 1) reset robot like base (this will also set time_steps using _forced_time_steps if present)
        super()._resample_command(env_ids)

        # clear force flag
        if hasattr(self, "_forced_time_steps"):
            delattr(self, "_forced_time_steps")

        if (not self.cfg.track_object) or (self.obj is None) or len(env_ids) == 0:
            return

        # 2) set object to the *aligned* reference at current (resampled) time_step
        obj_pos = self.object_pos_w[env_ids]
        obj_quat = self.object_quat_w[env_ids]

        # 3) write pose
        self.obj.write_root_pose_to_sim(torch.cat([obj_pos, obj_quat], dim=-1), env_ids=env_ids)

        # 4) set velocity to aligned reference (helps reduce depenetration impulses)
        #修改
        zero_vel = torch.zeros((len(env_ids), 6), dtype=torch.float32, device=self.device)
        self.obj.write_root_velocity_to_sim(zero_vel, env_ids=env_ids)

        # 5) optionally place a fixed support table under the reset object pose
        #    Only done on reset; the table should remain static during rollout.
        if bool(getattr(self.cfg, "place_table_on_reset", False)) and (self.table is not None):
            table_pos = obj_pos.clone()
            table_pos[:, 0] += float(self.cfg.table_xy_offset[0])
            table_pos[:, 1] += float(self.cfg.table_xy_offset[1])
            table_pos[:, 2] = self._env.scene.env_origins[env_ids, 2] + float(self.cfg.table_root_z)

            table_quat = torch.tensor(
                self.cfg.table_quat_w,
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0).repeat(len(env_ids), 1)

            # RigidObject / Articulation tables can be moved per-env.
            if hasattr(self.table, "write_root_pose_to_sim"):
                self.table.write_root_pose_to_sim(
                    torch.cat([table_pos, table_quat], dim=-1),
                    env_ids=env_ids,
                )
                if hasattr(self.table, "write_root_velocity_to_sim"):
                    self.table.write_root_velocity_to_sim(
                        torch.zeros((len(env_ids), 6), dtype=torch.float32, device=self.device),
                        env_ids=env_ids,
                    )
            else:
                # AssetBaseCfg -> XFormPrim: skip dynamic placement here.
                # In the current IsaacLab build, moving per-env XFormPrim tables at reset
                # is not stable and causes index errors. Keep the static scene pose instead.
                if not hasattr(self, "_warned_table_xform_skip"):
                    print(
                        "[MotionCommandWithObject] table is XFormPrim/AssetBase; "
                        "skip dynamic table placement on reset. "
                        "Use the static table pose in tracking_env_cfg_dual.py, or convert the table to RigidObjectCfg."
                    )
                    self._warned_table_xform_skip = True

@configclass
class MotionCommandWithObjectCfg(MotionCommandCfg):
    class_type: type = MotionCommandWithObject
    object_asset_name: str = "box"
    track_object: bool = True

    # --- Optional fixed support placement on reset ---
    # The table is NOT tracked every step. We only move it once during reset so that
    # the table is automatically aligned under the object pose chosen from the motion clip.
    table_asset_name: str | None = None
    place_table_on_reset: bool = False
    # table_xy_offset is applied in world XY after using the reset object position.
    table_xy_offset: tuple[float, float] = (0.0, 0.0)
    # table_root_z is the table root height in each env-local frame, not the tabletop height.
    table_root_z: float = 0.0
    table_quat_w: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    # Minimum valid root height when the tracked object rests on the support plane.
    # - center-rooted cuboid: usually half object height
    # - rooted table CAD whose root sits on a bottom corner/foot: use 0.0
    object_root_height_on_ground: float | None = None
    # Constant local-frame correction applied to the dataset object quaternion before writing the USD pose.
    object_rot_offset_local: tuple[float, float, float, float] | None = None
    # Optional constant local-frame position correction applied in the dataset object frame before writing the USD pose.
    object_pos_offset_local: tuple[float, float, float] | None = None

    # --- Start frame selection (leader only; i.e. sync_with is None) ---
    # preferred_start_step >= 0 : always start from that frame index
    # preferred_start_step == -1: auto pick a frame where the tracked object is near the support plane and centered
    preferred_start_step: int = 0
    prefer_ground_centered_start: bool = False

    # Backward-compatible aliases used by some env cfgs:
    # If provided, z_tol overrides preferred_start_ground_z_tol.
    z_tol: float | None = None
    # Max XY distance (meters) from tracked object to midpoint between the two robot roots when auto-picking.
    xy_tol: float | None = 0.25

    # Tolerance (meters) to consider the tracked object "on support" when auto-picking.
    preferred_start_ground_z_tol: float = 0.03