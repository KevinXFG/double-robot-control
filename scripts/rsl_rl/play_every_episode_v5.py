"""Play continuously and save one file per completed episode.

Based on the user's working play.py compatibility logic.
Main behavior:
- forces single-environment logging
- keeps playing continuously
- every completed episode is saved to its own file:
  - .xlsx (recommended): sheets = meta, joint, base, contact, box
- joint sheet now includes joint position, joint velocity, and joint torque
  - .csv : one wide table
- ONNX export is disabled by default so logging is not interrupted by exporter issues
"""

import argparse
import copy
import csv
import os
import pathlib
import sys
from typing import Iterable

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play continuously and save one file per completed episode.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=0, help="Video length in steps. Use 0 to record one full video per completed episode.")
parser.add_argument("--camera_preset", type=str, default="dual_carry_fixed", choices=["default", "dual_carry_fixed", "dual_carry_follow_asset"], help="Viewer camera preset for play/video recording.")
parser.add_argument("--camera_eye", type=float, nargs=3, default=None, help="Optional override for viewer eye position: x y z.")
parser.add_argument("--camera_lookat", type=float, nargs=3, default=None, help="Optional override for viewer lookat point: x y z.")
parser.add_argument("--camera_env_index", type=int, default=0, help="Viewer env index for camera rendering.")
parser.add_argument("--camera_follow_asset", type=str, default=None, help="Asset name used by the dual_carry_follow_asset preset, e.g. box or table.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=1, help="Must be 1 for per-episode logging.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to local motion npz (overrides wandb_path)")
parser.add_argument("--motion_file2", type=str, default=None, help="Path to local motion npz for robot2 (dual)")
parser.add_argument("--model_path", type=str, default=None, help="Direct path to model checkpoint file (.pt)")
parser.add_argument(
    "--log_file_name",
    type=str,
    default="play_episode_log.xlsx",
    help="Base output file name. Files become <stem>_ep0000.xlsx or .csv.",
)
parser.add_argument(
    "--save_format",
    type=str,
    default="auto",
    choices=["auto", "xlsx", "csv"],
    help="Output format. auto infers from --log_file_name; defaults to xlsx if no extension.",
)
parser.add_argument(
    "--export_onnx",
    action="store_true",
    default=False,
    help="Export ONNX after loading. Disabled by default to avoid exporter errors interrupting logging.",
)
parser.add_argument(
    "--max_episodes",
    type=int,
    default=0,
    help="If > 0, stop after saving this many completed episodes. 0 means keep running.",
)
parser.add_argument(
    "--max_log_steps",
    dest="max_episodes",
    type=int,
    help="Backward-compatible alias for --max_episodes.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import pandas as pd
import numpy as np
import torch
import imageio.v2 as imageio
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx


def _upgrade_legacy_rsl_rl_cfg(train_cfg: dict) -> dict:
    cfg = copy.deepcopy(train_cfg)
    cfg.setdefault("algorithm", {})
    if isinstance(cfg["algorithm"], dict):
        cfg["algorithm"].setdefault("class_name", "PPO")

    if "actor" in cfg and "critic" in cfg:
        if isinstance(cfg["actor"], dict):
            cfg["actor"].setdefault("class_name", "MLPModel")
            cfg["actor"].setdefault("obs_normalization", False)
            cfg["actor"].setdefault(
                "distribution_cfg",
                {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
            )
        if isinstance(cfg["critic"], dict):
            cfg["critic"].setdefault("class_name", "MLPModel")
            cfg["critic"].setdefault("obs_normalization", False)
            cfg["critic"].setdefault("distribution_cfg", None)
        return cfg

    policy = cfg.get("policy", None)
    if policy is None:
        raise KeyError(f"train_cfg has neither actor/critic nor policy. keys={list(cfg.keys())}")
    if not isinstance(policy, dict):
        raise TypeError(f"train_cfg['policy'] should be dict, got {type(policy)}")

    activation = policy.get("activation", "elu")
    actor_hidden_dims = policy.get("actor_hidden_dims", [512, 256, 128])
    critic_hidden_dims = policy.get("critic_hidden_dims", [512, 256, 128])
    init_std = policy.get("init_noise_std", 1.0)
    noise_std_type = policy.get("noise_std_type", "scalar")

    cfg["actor"] = {
        "class_name": "MLPModel",
        "hidden_dims": actor_hidden_dims,
        "activation": activation,
        "obs_normalization": policy.get("actor_obs_normalization", False),
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": init_std,
            "std_type": noise_std_type,
        },
    }
    cfg["critic"] = {
        "class_name": "MLPModel",
        "hidden_dims": critic_hidden_dims,
        "activation": activation,
        "obs_normalization": policy.get("critic_obs_normalization", False),
        "distribution_cfg": None,
    }
    return cfg


def _get_policy(alg):
    if hasattr(alg, "get_policy"):
        return alg.get_policy()
    if hasattr(alg, "policy"):
        return alg.policy
    raise AttributeError(f"Cannot find policy in algorithm: {type(alg)}")


def _get_obs_normalizer(runner):
    if hasattr(runner, "obs_normalizer"):
        return runner.obs_normalizer
    if hasattr(runner, "observation_normalizer"):
        return runner.observation_normalizer
    return None


def _safe_setattr(obj, name: str, value):
    try:
        setattr(obj, name, value)
    except Exception:
        pass


def apply_viewer_camera_settings(env_cfg, args_cli):
    viewer = getattr(env_cfg, "viewer", None)
    if viewer is None:
        print("[INFO] No viewer configuration found in env_cfg; camera preset skipped.")
        return None

    if args_cli.camera_preset == "dual_carry_fixed":
        eye = (3.4, -2.8, 1.35)
        lookat = (0.0, 0.0, 0.90)
        _safe_setattr(viewer, "origin_type", "env")
    elif args_cli.camera_preset == "dual_carry_follow_asset":
        eye = (2.8, -2.4, 1.0)
        lookat = (0.0, 0.0, 0.85)
        _safe_setattr(viewer, "origin_type", "asset_root")
        _safe_setattr(viewer, "asset_name", args_cli.camera_follow_asset or "box")
    else:
        eye = getattr(viewer, "eye", (3.0, 3.0, 3.0))
        lookat = getattr(viewer, "lookat", (0.0, 0.0, 0.0))

    if args_cli.camera_eye is not None:
        eye = tuple(float(v) for v in args_cli.camera_eye)
    if args_cli.camera_lookat is not None:
        lookat = tuple(float(v) for v in args_cli.camera_lookat)

    _safe_setattr(viewer, "eye", tuple(eye))
    _safe_setattr(viewer, "lookat", tuple(lookat))
    _safe_setattr(viewer, "env_index", int(args_cli.camera_env_index))

    camera_info = {
        "camera_preset": args_cli.camera_preset,
        "eye": tuple(eye),
        "lookat": tuple(lookat),
        "env_index": int(args_cli.camera_env_index),
        "follow_asset": getattr(viewer, "asset_name", None) if getattr(viewer, "origin_type", None) == "asset_root" else None,
    }
    print(f"[INFO] Viewer camera settings: {camera_info}")
    return camera_info


def quat_wxyz_to_euler_xyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = torch.asin(torch.clamp(sinp, -1.0, 1.0))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)
    return torch.stack([roll, pitch, yaw], dim=-1)


def get_joint_torque(robot) -> torch.Tensor:
    candidates = ["applied_torque", "computed_torque", "joint_effort", "joint_effort_target"]
    for name in candidates:
        if hasattr(robot.data, name):
            value = getattr(robot.data, name)
            if value is not None:
                return value
    raise AttributeError(f"No torque-like field found for robot.data. Tried: {candidates}")


def sanitize_csv_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_").replace(" ", "_").replace(":", "_").replace(",", "_")


def build_joint_columns(prefix: str, joint_names: Iterable[str]) -> list[str]:
    cols = []
    for joint_name in joint_names:
        safe = sanitize_csv_name(str(joint_name))
        cols.append(f"{prefix}_joint_pos__{safe}")
    for joint_name in joint_names:
        safe = sanitize_csv_name(str(joint_name))
        cols.append(f"{prefix}_joint_vel__{safe}")
    for joint_name in joint_names:
        safe = sanitize_csv_name(str(joint_name))
        cols.append(f"{prefix}_joint_torque__{safe}")
    return cols


def values_for_joint_columns(joint_pos: torch.Tensor, joint_vel: torch.Tensor, joint_tau: torch.Tensor) -> list[float]:
    vals = []
    vals.extend(float(v) for v in joint_pos.detach().cpu().tolist())
    vals.extend(float(v) for v in joint_vel.detach().cpu().tolist())
    vals.extend(float(v) for v in joint_tau.detach().cpu().tolist())
    return vals


def build_xyz_columns(prefix: str) -> list[str]:
    return [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]


def tensor_xyz_list(v: torch.Tensor) -> list[float]:
    return [float(v[0]), float(v[1]), float(v[2])]


def get_sensor(scene, name: str):
    try:
        return scene.sensors[name]
    except Exception:
        return None


def get_scene_entity_optional(scene, name: str):
    try:
        return scene[name]
    except Exception:
        return None


def find_logged_object(scene):
    """Return (entity, name) for the first available tracked object-like scene entity.

    Priority keeps backward compatibility with the original box-carry logger,
    while also supporting table-carry scenes.
    """
    for name in ["box", "table", "object", "Box", "Table", "Object"]:
        entity = get_scene_entity_optional(scene, name)
        if entity is not None:
            return entity, name
    return None, None


def sensor_net_forces_w(sensor) -> torch.Tensor | None:
    if sensor is None:
        return None
    data = getattr(sensor, "data", None)
    if data is None:
        return None
    if hasattr(data, "net_forces_w"):
        value = getattr(data, "net_forces_w")
        if value is not None:
            return value
    return None


def sensor_force_matrix_w(sensor) -> torch.Tensor | None:
    if sensor is None:
        return None
    data = getattr(sensor, "data", None)
    if data is None:
        return None
    if hasattr(data, "force_matrix_w"):
        value = getattr(data, "force_matrix_w")
        if value is not None:
            return value
    return None


def force_from_force_matrix(sensor, env_id: int) -> torch.Tensor | None:
    fm = sensor_force_matrix_w(sensor)
    if fm is None:
        return None
    try:
        value = fm[env_id]
        while value.ndim > 1:
            value = value[0]
        if value.numel() >= 3:
            return value[:3]
    except Exception:
        return None
    return None


def resolve_body_ids(robot, names: list[str]) -> list[int]:
    ids = []
    for name in names:
        if name not in robot.body_names:
            raise ValueError(f"Body name '{name}' not found. Available body names: {robot.body_names}")
        ids.append(robot.body_names.index(name))
    return ids


def infer_output_spec(log_dir: str, requested_name: str, save_format: str) -> tuple[str, str, str]:
    stem, ext = os.path.splitext(requested_name)
    ext = ext.lower()
    if save_format == "auto":
        if ext == ".csv":
            fmt = "csv"
        elif ext in [".xlsx", ".xlsm"]:
            fmt = "xlsx"
        else:
            fmt = "xlsx"
    else:
        fmt = save_format
    if not stem:
        stem = "play_episode_log"
    return log_dir, stem, fmt


def save_episode_xlsx(path: str, meta_df: pd.DataFrame, joint_df: pd.DataFrame, base_df: pd.DataFrame, contact_df: pd.DataFrame, box_df: pd.DataFrame):
    # Lazy import so CSV mode does not require openpyxl at startup.
    from openpyxl import Workbook
    from openpyxl.utils.dataframe import dataframe_to_rows

    wb = Workbook()
    first = True
    for sheet_name, df in [("meta", meta_df), ("joint", joint_df), ("base", base_df), ("contact", contact_df), ("box", box_df)]:
        if first:
            ws = wb.active
            ws.title = sheet_name
            first = False
        else:
            ws = wb.create_sheet(title=sheet_name)
        for row in dataframe_to_rows(df, index=False, header=True):
            ws.append(row)
    wb.save(path)


def save_episode_outputs(out_dir: str, base_stem: str, out_fmt: str, episode_idx: int,
                         meta_df: pd.DataFrame, joint_df: pd.DataFrame, base_df: pd.DataFrame,
                         contact_df: pd.DataFrame, box_df: pd.DataFrame, wide_df: pd.DataFrame | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{base_stem}_ep{episode_idx:04d}" + (".xlsx" if out_fmt == "xlsx" else ".csv"))
    if out_fmt == "xlsx":
        save_episode_xlsx(out_path, meta_df, joint_df, base_df, contact_df, box_df)
    else:
        if wide_df is None:
            raise ValueError("wide_df is required for csv output")
        wide_df.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL)
    return out_path



def capture_video_frame(render_env):
    frame = render_env.render()
    if frame is None:
        return None
    if isinstance(frame, (list, tuple)):
        frame = frame[0]
    if isinstance(frame, torch.Tensor):
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.ndim == 4:
        frame = frame[0]
    if frame.ndim != 3:
        return None
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    if frame.dtype != np.uint8:
        if np.nanmax(frame) <= 1.0:
            frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        else:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def save_episode_video(path: str, frames: list, fps: int) -> str | None:
    if frames is None or len(frames) == 0:
        return None
    writer = imageio.get_writer(
        path,
        fps=max(1, int(fps)),
        codec="libx264",
        ffmpeg_params=["-profile:v", "baseline", "-level", "4.0", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    return path

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    if args_cli.num_envs != 1:
        raise ValueError("This one-episode logger requires --num_envs 1.")
    env_cfg.scene.num_envs = 1
    camera_info = apply_viewer_camera_settings(env_cfg, args_cli)

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    if args_cli.wandb_path:
        import wandb
        run_path = args_cli.wandb_path
        api = wandb.Api()
        if "model" in args_cli.wandb_path:
            run_path = "/".join(args_cli.wandb_path.split("/")[:-1])
        wandb_run = api.run(run_path)
        files = [file.name for file in wandb_run.files() if "model" in file.name]
        if "model" in args_cli.wandb_path:
            file = args_cli.wandb_path.split("/")[-1]
        else:
            file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))
        wandb_file = wandb_run.file(str(file))
        wandb_file.download("./logs/rsl_rl/temp", replace=True)
        print(f"[INFO]: Loading model checkpoint from: {run_path}/{file}")
        resume_path = f"./logs/rsl_rl/temp/{file}"
        if args_cli.motion_file is not None:
            print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
            env_cfg.commands.motion.motion_file = args_cli.motion_file
        art = next((a for a in wandb_run.used_artifacts() if a.type == "motions"), None)
        if art is not None:
            env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")
    else:
        if args_cli.motion_file is not None:
            env_cfg.commands.motion.motion_file = args_cli.motion_file
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion2") and args_cli.motion_file2 is not None:
            env_cfg.commands.motion2.motion_file = args_cli.motion_file2
        if args_cli.model_path is not None:
            resume_path = args_cli.model_path
            print(f"[INFO]: Loading model checkpoint from direct path: {resume_path}")
        else:
            print(f"[INFO] Loading experiment from directory: {log_root_path}")
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    log_dir = os.path.dirname(resume_path)

    video_folder = os.path.join(log_dir, "videos", "play")
    _, video_stem, _ = infer_output_spec(log_dir, args_cli.log_file_name, args_cli.save_format)
    video_name_prefix = f"{video_stem}_video"
    video_mode = "disabled"
    if args_cli.video:
        os.makedirs(video_folder, exist_ok=True)
        if args_cli.video_length is not None and args_cli.video_length > 0:
            video_mode = "fixed_clip"
            print(f"[INFO] Manual video recording enabled: fixed clip of {int(args_cli.video_length)} steps.")
        else:
            video_mode = "full_episode"
            print("[INFO] Manual video recording enabled: one full video per completed episode.")
        print_dict({"video_folder": video_folder, "name_prefix": video_name_prefix, "video_mode": video_mode}, nesting=4)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    render_env = env
    env = RslRlVecEnvWrapper(env)

    raw_train_cfg = agent_cfg.to_dict()
    train_cfg = _upgrade_legacy_rsl_rl_cfg(raw_train_cfg)
    ppo_runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    if args_cli.export_onnx:
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
        os.makedirs(export_model_dir, exist_ok=True)
        try:
            export_motion_policy_as_onnx(
                env.unwrapped,
                _get_policy(ppo_runner.alg),
                normalizer=_get_obs_normalizer(ppo_runner),
                path=export_model_dir,
                filename="policy.onnx",
            )
            onnx_path = os.path.join(export_model_dir, "policy.onnx")
            if os.path.exists(onnx_path):
                attach_onnx_metadata(
                    env.unwrapped,
                    args_cli.wandb_path if args_cli.wandb_path else "none",
                    path=export_model_dir,
                    filename="policy.onnx",
                )
            else:
                print(f"[WARNING] Skip attach_onnx_metadata because ONNX file was not created: {onnx_path}")
        except Exception as e:
            print(f"[WARNING] ONNX export failed during play: {e}")

    obs, _ = env.reset()
    sim_env = env.unwrapped
    video_fps = max(1, int(round(1.0 / float(sim_env.step_dt))))
    current_video_frames = []
    if args_cli.video:
        first_frame = capture_video_frame(render_env)
        if first_frame is not None:
            current_video_frames.append(first_frame)
    scene = sim_env.scene
    env_id = 0

    robot1 = scene["robot"]
    robot2 = scene["robot2"]
    tracked_object, tracked_object_name = find_logged_object(scene)

    sensor_all_r1 = get_sensor(scene, "contact_forces")
    sensor_all_r2 = get_sensor(scene, "contact_forces2")
    sensor_lh_box_r1 = get_sensor(scene, "left_hand_box_contact")
    sensor_rh_box_r1 = get_sensor(scene, "right_hand_box_contact")
    sensor_lh_box_r2 = get_sensor(scene, "left_hand_box_contact2")
    sensor_rh_box_r2 = get_sensor(scene, "right_hand_box_contact2")

    foot_ids_r1 = resolve_body_ids(robot1, ["left_ankle_roll_link", "right_ankle_roll_link"])
    foot_ids_r2 = resolve_body_ids(robot2, ["left_ankle_roll_link", "right_ankle_roll_link"])
    hand_ids_r1 = resolve_body_ids(robot1, ["left_wrist_yaw_link", "right_wrist_yaw_link"])
    hand_ids_r2 = resolve_body_ids(robot2, ["left_wrist_yaw_link", "right_wrist_yaw_link"])

    out_dir, out_stem, out_fmt = infer_output_spec(log_dir, args_cli.log_file_name, args_cli.save_format)
    print(f"[INFO] per-episode output directory: {out_dir}")
    print(f"[INFO] per-episode output stem: {out_stem}")
    print(f"[INFO] output format: {out_fmt}")
    if args_cli.max_episodes > 0:
        print(f"[INFO] will stop after {args_cli.max_episodes} completed episodes")

    hand_contact_mode = "filtered_hand_box" if all(
        s is not None for s in [sensor_lh_box_r1, sensor_rh_box_r1, sensor_lh_box_r2, sensor_rh_box_r2]
    ) else "fallback_total_hand_contact"
    print(f"[INFO] hand contact logging mode: {hand_contact_mode}")
    if tracked_object is not None:
        print(f"[INFO] object logging source: scene entity '{tracked_object_name}'")
    else:
        print("[INFO] object logging source: virtual object from command terms (no real scene object found)")

    shared_header = [
        "step", "episode", "env_id", "sim_time", "done_this_step", "hand_contact_mode", "motion_ref_step", "motion2_ref_step",
    ]
    joint_cols = shared_header + build_joint_columns("r1", robot1.joint_names) + build_joint_columns("r2", robot2.joint_names)
    base_cols = shared_header + [
        "r1_base_lin_vel_x", "r1_base_lin_vel_y", "r1_base_lin_vel_z",
        "r1_base_ang_vel_x", "r1_base_ang_vel_y", "r1_base_ang_vel_z",
        "r2_base_lin_vel_x", "r2_base_lin_vel_y", "r2_base_lin_vel_z",
        "r2_base_ang_vel_x", "r2_base_ang_vel_y", "r2_base_ang_vel_z",
    ]
    contact_cols = shared_header + build_xyz_columns("r1_left_foot_contact_force") + build_xyz_columns("r1_right_foot_contact_force") + build_xyz_columns("r2_left_foot_contact_force") + build_xyz_columns("r2_right_foot_contact_force") + build_xyz_columns("r1_left_hand_contact_force") + build_xyz_columns("r1_right_hand_contact_force") + build_xyz_columns("r2_left_hand_contact_force") + build_xyz_columns("r2_right_hand_contact_force")
    box_cols = shared_header + [
        "box_pos_x", "box_pos_y", "box_pos_z",
        "box_quat_w", "box_quat_x", "box_quat_y", "box_quat_z",
        "box_roll", "box_pitch", "box_yaw",
        "box_lin_vel_x", "box_lin_vel_y", "box_lin_vel_z",
        "box_ang_vel_x", "box_ang_vel_y", "box_ang_vel_z",
    ]
    wide_cols = joint_cols + [c for c in base_cols if c not in shared_header] + [c for c in contact_cols if c not in shared_header] + [c for c in box_cols if c not in shared_header]

    joint_rows, base_rows, contact_rows, box_rows, wide_rows = [], [], [], [], []
    timestep = 0
    episode_idx = 0

    def reset_buffers():
        return [], [], [], [], []

    def save_current_episode(completed: bool, interrupted: bool):
        nonlocal joint_rows, base_rows, contact_rows, box_rows, wide_rows, current_video_frames
        if len(joint_rows) == 0:
            return None
        out_path = os.path.join(out_dir, f"{out_stem}_ep{episode_idx:04d}" + (".xlsx" if out_fmt == "xlsx" else ".csv"))
        video_path = ""
        if args_cli.video:
            video_path = os.path.join(video_folder, f"{video_name_prefix}_ep{episode_idx:04d}.mp4")
            saved_video = save_episode_video(video_path, current_video_frames, video_fps)
            video_path = saved_video or ""
        joint_df = pd.DataFrame(joint_rows, columns=joint_cols)
        base_df = pd.DataFrame(base_rows, columns=base_cols)
        contact_df = pd.DataFrame(contact_rows, columns=contact_cols)
        box_df = pd.DataFrame(box_rows, columns=box_cols)
        meta_df = pd.DataFrame([{
            "task": args_cli.task,
            "model_path": str(args_cli.model_path),
            "motion_file": str(args_cli.motion_file),
            "motion_file2": str(args_cli.motion_file2),
            "output_path": out_path,
            "output_format": out_fmt,
            "num_envs": 1,
            "episode_idx": int(episode_idx),
            "completed_episode": int(completed),
            "interrupted": int(interrupted),
            "num_steps_saved": len(joint_rows),
            "object_entity_name": str(tracked_object_name) if tracked_object_name is not None else "virtual_object_from_command",
            "has_real_scene_object": int(tracked_object is not None),
            "video_enabled": int(args_cli.video),
            "video_mode": str(video_mode),
            "video_folder": str(video_folder) if args_cli.video else "",
            "video_name_prefix": str(video_name_prefix) if args_cli.video else "",
            "video_output_path": str(video_path),
            "video_num_frames": int(len(current_video_frames)) if args_cli.video else 0,
            "video_fps": int(video_fps) if args_cli.video else 0,
            "camera_preset": str(args_cli.camera_preset),
            "camera_eye": "" if camera_info is None else str(camera_info.get("eye")),
            "camera_lookat": "" if camera_info is None else str(camera_info.get("lookat")),
            "camera_env_index": int(args_cli.camera_env_index),
            "camera_follow_asset": "" if camera_info is None else str(camera_info.get("follow_asset")),
        }])
        wide_df = pd.DataFrame(wide_rows, columns=wide_cols) if out_fmt == "csv" else None
        saved_path = save_episode_outputs(out_dir, out_stem, out_fmt, episode_idx, meta_df, joint_df, base_df, contact_df, box_df, wide_df)
        print(f"[INFO] Saved episode {episode_idx} to: {saved_path}")
        if video_path:
            print(f"[INFO] Saved episode video {episode_idx} to: {video_path}")
        joint_rows, base_rows, contact_rows, box_rows, wide_rows = reset_buffers()
        current_video_frames = []
        return saved_path

    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                actions = policy(obs)
                step_out = env.step(actions)
                if len(step_out) == 4:
                    obs, rew, dones, infos = step_out
                else:
                    obs, rew, terminated, truncated, infos = step_out
                    dones = terminated | truncated

                done_this_step = bool(dones[env_id].item()) if torch.is_tensor(dones) else bool(dones[env_id])

                r1_joint_pos = robot1.data.joint_pos[env_id]
                r2_joint_pos = robot2.data.joint_pos[env_id]
                r1_joint_vel = robot1.data.joint_vel[env_id]
                r2_joint_vel = robot2.data.joint_vel[env_id]
                r1_joint_tau = get_joint_torque(robot1)[env_id]
                r2_joint_tau = get_joint_torque(robot2)[env_id]
                r1_base_lin = robot1.data.root_lin_vel_w[env_id]
                r1_base_ang = robot1.data.root_ang_vel_w[env_id]
                r2_base_lin = robot2.data.root_lin_vel_w[env_id]
                r2_base_ang = robot2.data.root_ang_vel_w[env_id]

                all_forces_r1 = sensor_net_forces_w(sensor_all_r1)
                all_forces_r2 = sensor_net_forces_w(sensor_all_r2)
                if all_forces_r1 is None or all_forces_r2 is None:
                    raise RuntimeError("contact_forces/contact_forces2 sensor data not available.")
                all_forces_r1 = all_forces_r1[env_id]
                all_forces_r2 = all_forces_r2[env_id]
                r1_lf = all_forces_r1[foot_ids_r1[0]]
                r1_rf = all_forces_r1[foot_ids_r1[1]]
                r2_lf = all_forces_r2[foot_ids_r2[0]]
                r2_rf = all_forces_r2[foot_ids_r2[1]]
                r1_lh = force_from_force_matrix(sensor_lh_box_r1, env_id)
                r1_rh = force_from_force_matrix(sensor_rh_box_r1, env_id)
                r2_lh = force_from_force_matrix(sensor_lh_box_r2, env_id)
                r2_rh = force_from_force_matrix(sensor_rh_box_r2, env_id)
                if r1_lh is None:
                    r1_lh = all_forces_r1[hand_ids_r1[0]]
                if r1_rh is None:
                    r1_rh = all_forces_r1[hand_ids_r1[1]]
                if r2_lh is None:
                    r2_lh = all_forces_r2[hand_ids_r2[0]]
                if r2_rh is None:
                    r2_rh = all_forces_r2[hand_ids_r2[1]]

                cmd1 = sim_env.command_manager.get_term("motion") if hasattr(sim_env, "command_manager") else None
                cmd2 = sim_env.command_manager.get_term("motion2") if hasattr(sim_env, "command_manager") else None
                motion_ref_step = int(cmd1.time_steps[env_id].item()) if cmd1 is not None and hasattr(cmd1, "time_steps") else -1
                motion2_ref_step = int(cmd2.time_steps[env_id].item()) if cmd2 is not None and hasattr(cmd2, "time_steps") else -1

                if tracked_object is not None:
                    box_pos = tracked_object.data.root_pos_w[env_id]
                    box_quat = tracked_object.data.root_quat_w[env_id]
                    box_lin = tracked_object.data.root_lin_vel_w[env_id]
                    box_ang = tracked_object.data.root_ang_vel_w[env_id]
                elif cmd1 is not None and all(hasattr(cmd1, name) for name in [
                    "robot_object_pos_w", "robot_object_quat_w", "robot_object_lin_vel_w", "robot_object_ang_vel_w"
                ]):
                    box_pos = cmd1.robot_object_pos_w[env_id]
                    box_quat = cmd1.robot_object_quat_w[env_id]
                    box_lin = cmd1.robot_object_lin_vel_w[env_id]
                    box_ang = cmd1.robot_object_ang_vel_w[env_id]
                else:
                    nan3 = torch.full((3,), float("nan"), device=robot1.device)
                    nan4 = torch.full((4,), float("nan"), device=robot1.device)
                    box_pos = nan3
                    box_quat = nan4
                    box_lin = nan3
                    box_ang = nan3
                box_rpy = quat_wxyz_to_euler_xyz(box_quat.unsqueeze(0))[0] if torch.isfinite(box_quat).all() else torch.full((3,), float("nan"), device=box_quat.device)

                sim_time = float(timestep * sim_env.step_dt)
                shared_row = [int(timestep), int(episode_idx), int(env_id), sim_time, int(done_this_step), hand_contact_mode, motion_ref_step, motion2_ref_step]
                joint_row = shared_row + values_for_joint_columns(r1_joint_pos, r1_joint_vel, r1_joint_tau) + values_for_joint_columns(r2_joint_pos, r2_joint_vel, r2_joint_tau)
                base_row = shared_row + [float(r1_base_lin[0]), float(r1_base_lin[1]), float(r1_base_lin[2]), float(r1_base_ang[0]), float(r1_base_ang[1]), float(r1_base_ang[2]), float(r2_base_lin[0]), float(r2_base_lin[1]), float(r2_base_lin[2]), float(r2_base_ang[0]), float(r2_base_ang[1]), float(r2_base_ang[2])]
                contact_row = shared_row + tensor_xyz_list(r1_lf) + tensor_xyz_list(r1_rf) + tensor_xyz_list(r2_lf) + tensor_xyz_list(r2_rf) + tensor_xyz_list(r1_lh) + tensor_xyz_list(r1_rh) + tensor_xyz_list(r2_lh) + tensor_xyz_list(r2_rh)
                box_row = shared_row + [float(box_pos[0]), float(box_pos[1]), float(box_pos[2]), float(box_quat[0]), float(box_quat[1]), float(box_quat[2]), float(box_quat[3]), float(box_rpy[0]), float(box_rpy[1]), float(box_rpy[2]), float(box_lin[0]), float(box_lin[1]), float(box_lin[2]), float(box_ang[0]), float(box_ang[1]), float(box_ang[2])]
                wide_row = joint_row + base_row[len(shared_header):] + contact_row[len(shared_header):] + box_row[len(shared_header):]

                joint_rows.append(joint_row)
                base_rows.append(base_row)
                contact_rows.append(contact_row)
                box_rows.append(box_row)
                wide_rows.append(wide_row)

                timestep += 1

                if args_cli.video:
                    frame = capture_video_frame(render_env)
                    if frame is not None:
                        current_video_frames.append(frame)
                    if video_mode == "fixed_clip" and len(current_video_frames) >= max(2, int(args_cli.video_length)):
                        print("[INFO] Fixed-length video clip completed.")
                        save_current_episode(completed=False, interrupted=False)
                        break

                if done_this_step:
                    save_current_episode(completed=True, interrupted=False)
                    episode_idx += 1
                    timestep = 0
                    obs, _ = env.reset()
                    if args_cli.video:
                        first_frame = capture_video_frame(render_env)
                        if first_frame is not None:
                            current_video_frames.append(first_frame)
                    if args_cli.max_episodes > 0 and episode_idx >= args_cli.max_episodes:
                        break
                    continue

    except KeyboardInterrupt:
        print("[WARNING] KeyboardInterrupt received. Saving current partial episode.")
        save_current_episode(completed=False, interrupted=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
