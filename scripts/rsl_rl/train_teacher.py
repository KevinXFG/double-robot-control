# Copyright (c) 2025, BeyondMimic Project
# SPDX-License-Identifier: BSD-3-Clause

"""
教师策略训练脚本
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Train teacher policy with privileged observations")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--experiment_name", type=str, default=None, help="Experiment name for logging.")

# Motion file arguments
parser.add_argument("--motion_file", type=str, default=None, help="Path to local motion npz (overrides registry).")
parser.add_argument("--registry_name", type=str, default=None,
                    help="The name of the wandb registry (if not using --motion_file).")

# RSL-RL arguments (removed --headless and --device as they are added by AppLauncher)
parser.add_argument("--resume", action="store_true", default=False, help="Resume training from a checkpoint.")
parser.add_argument("--load_run", type=str, default=None, help="Name of the run to load.")
parser.add_argument("--load_checkpoint", type=str, default=None, help="Checkpoint to load.")

# AppLauncher arguments (this will add --headless, --device, etc.)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import torch
from datetime import datetime

from isaaclab.envs import (
    DirectMARLEnv,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401

# Use custom OnPolicyRunner that supports motion tracking
try:
    from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner
except ImportError:
    print("[WARN] Could not import MotionOnPolicyRunner, falling back to standard OnPolicyRunner")
    from rsl_rl.runners import OnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train teacher policy with privileged observations."""

    print("[DEBUG] >>> entered main()", flush=True)

    # ========== 覆盖配置 ==========
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        agent_cfg.seed = args_cli.seed

    env_cfg.sim.device = args_cli.device
    agent_cfg.device = args_cli.device

    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.resume:
        agent_cfg.resume = True
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.load_checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.load_checkpoint

    print("[DEBUG] env_cfg / agent_cfg prepared", flush=True)

    # ========== motion file ==========
    if args_cli.motion_file is not None:
        registry_name = "none"
        motion_file_path = os.path.abspath(args_cli.motion_file)
        env_cfg.commands.motion.motion_file = motion_file_path
        print(f"[INFO] Using local motion file: {motion_file_path}", flush=True)
    else:
        if args_cli.registry_name is None:
            raise ValueError("Please provide either --motion_file or --registry_name")

        registry_name = args_cli.registry_name
        if ":" not in registry_name:
            registry_name += ":latest"

        import pathlib
        import wandb

        print(f"[INFO] Loading motion from WandB registry: {registry_name}", flush=True)
        api = wandb.Api()
        artifact = api.artifact(registry_name)
        motion_file_path = str(pathlib.Path(artifact.download()) / "motion.npz")
        env_cfg.commands.motion.motion_file = motion_file_path
        print(f"[INFO] Downloaded motion file to: {motion_file_path}", flush=True)

    # ========== 日志目录 ==========
    log_root_path = os.path.join("logs", "rsl_rl", str(agent_cfg.experiment_name))
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}", flush=True)

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    print(f"[INFO] Run directory: {log_dir}", flush=True)

    # ========== 创建环境 ==========
    print(f"[DEBUG] before gym.make({args_cli.task})", flush=True)
    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None
    )
    print("[DEBUG] after gym.make()", flush=True)

    if args_cli.video:
        ...
        print("[INFO] Recording videos during training.", flush=True)
        ...

    if isinstance(env.unwrapped, DirectMARLEnv):
        print("[DEBUG] Converting MARL env to single-agent", flush=True)
        env = multi_agent_to_single_agent(env)

    env = RslRlVecEnvWrapper(env)
    print("[DEBUG] Wrapped env with RslRlVecEnvWrapper", flush=True)

    # ========== 创建 Runner ==========
    print("[INFO] Creating OnPolicyRunner...", flush=True)

    if 'MotionOnPolicyRunner' in str(type(OnPolicyRunner)):
        runner = OnPolicyRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=log_dir,
            device=agent_cfg.device,
            registry_name=registry_name
        )
    else:
        runner = OnPolicyRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=log_dir,
            device=agent_cfg.device
        )
    print("[DEBUG] OnPolicyRunner created", flush=True)

    # 小心：如果 fallback 到普通 OnPolicyRunner，这个方法可能不存在
    if hasattr(runner, "add_git_repo_to_log"):
        runner.add_git_repo_to_log(__file__)
        print("[DEBUG] Git state logged", flush=True)
    else:
        print("[WARN] runner has no add_git_repo_to_log, skip", flush=True)

    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Loading model checkpoint from: {resume_path}", flush=True)
        runner.load(resume_path)

    from isaaclab.utils.io import dump_pickle, dump_yaml
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)
    print("[DEBUG] Configs saved", flush=True)

    # ========== 开始训练 ==========
    print("[INFO] Starting teacher policy training...", flush=True)
    print(f"[INFO] Max iterations: {agent_cfg.max_iterations}", flush=True)
    print(f"[INFO] Number of environments: {env_cfg.scene.num_envs}", flush=True)
    print(f"[INFO] Device: {agent_cfg.device}", flush=True)

    try:
        print("[DEBUG] before runner.learn()", flush=True)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        print("[DEBUG] after runner.learn()", flush=True)
    except Exception as e:
        import traceback
        print("[ERROR] runner.learn() crashed:", e, flush=True)
        traceback.print_exc()
        raise

    print(f"[INFO] Training completed! Model saved to: {log_dir}", flush=True)

    env.close()
    print("[DEBUG] env closed", flush=True)


if __name__ == "__main__":
    # run the main function
    try:
        main()
        #print("[DEBUG] >>> entered main()")
    finally:
        # close sim app
        simulation_app.close()