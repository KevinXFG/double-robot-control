# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import copy
import os
import sys
from datetime import datetime
from pprint import pprint

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to local motion npz (overrides registry).")
parser.add_argument("--motion_file2", type=str, default=None, help="Path to robot2 motion npz.")
parser.add_argument("--registry_name", type=str, default=None, help="The name of the wandb registry (if not using --motion_file).")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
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
import torch

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
# 第一步：保留dump_yaml的正常导入，去掉dump_pickle的导入
from isaaclab.utils.io import dump_yaml  # 只导入存在的dump_yaml
import pickle  # 新增：导入pickle模块用于实现dump_pickle
from pathlib import Path  # 新增：处理文件路径

# 第二步：手动实现缺失的dump_pickle函数（兼容原代码的调用逻辑）
def dump_pickle(data, file_path: str | Path, overwrite: bool = True):
    """
    实现与isaaclab原dump_pickle一致功能的函数：将数据保存为pickle文件
    参数说明：
    - data: 要保存的任意Python数据（字典、列表、对象等）
    - file_path: 保存文件的路径（字符串或Path对象）
    - overwrite: 是否覆盖已存在的文件（默认True）
    """
    # 转换为Path对象，方便处理路径
    file_path = Path(file_path)
    # 检查文件是否存在且不允许覆盖
    if file_path.exists() and not overwrite:
        raise FileExistsError(f"文件 {file_path} 已存在，且overwrite=False")
    # 自动创建父目录（避免目录不存在报错）
    file_path.parent.mkdir(parents=True, exist_ok=True)
    # 写入pickle文件
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _upgrade_legacy_rsl_rl_cfg(train_cfg: dict) -> dict:
    """Convert old-style RSL-RL config with `policy` into new-style `actor`/`critic` config.

    This fixes errors like:
        KeyError: 'class_name'
    in new rsl_rl versions that expect:
        cfg["algorithm"]["class_name"]
        cfg["actor"]["class_name"]
        cfg["critic"]["class_name"]
    """
    cfg = copy.deepcopy(train_cfg)

    # ------------------------------------------------------------------
    # algorithm
    # ------------------------------------------------------------------
    cfg.setdefault("algorithm", {})
    if isinstance(cfg["algorithm"], dict):
        cfg["algorithm"].setdefault("class_name", "PPO")

    # ------------------------------------------------------------------
    # If already new-style actor/critic, just fill missing class_name.
    # ------------------------------------------------------------------
    if "actor" in cfg and "critic" in cfg:
        if isinstance(cfg["actor"], dict):
            cfg["actor"].setdefault("class_name", "MLPModel")
            cfg["actor"].setdefault("obs_normalization", False)
            # new rsl_rl usually expects distribution_cfg on actor
            cfg["actor"].setdefault(
                "distribution_cfg",
                {
                    "class_name": "GaussianDistribution",
                    "init_std": 1.0,
                    "std_type": "scalar",
                },
            )

        if isinstance(cfg["critic"], dict):
            cfg["critic"].setdefault("class_name", "MLPModel")
            cfg["critic"].setdefault("obs_normalization", False)
            cfg["critic"].setdefault("distribution_cfg", None)

        return cfg

    # ------------------------------------------------------------------
    # old-style policy -> actor/critic
    # ------------------------------------------------------------------
    policy = cfg.get("policy", None)
    if policy is None:
        raise KeyError(
            f"train_cfg 里既没有新版 actor/critic，也没有旧版 policy，无法构造 PPO。keys={list(cfg.keys())}"
        )

    if not isinstance(policy, dict):
        raise TypeError(f"train_cfg['policy'] 应该是 dict，但拿到的是: {type(policy)}")

    activation = policy.get("activation", "elu")
    actor_hidden_dims = policy.get("actor_hidden_dims", [512, 256, 128])
    critic_hidden_dims = policy.get("critic_hidden_dims", [512, 256, 128])
    init_std = policy.get("init_noise_std", 1.0)

    # optional old keys
    noise_std_type = policy.get("noise_std_type", "scalar")
    actor_obs_normalization = policy.get("actor_obs_normalization", False)
    critic_obs_normalization = policy.get("critic_obs_normalization", False)

    cfg["actor"] = {
        "class_name": "MLPModel",
        "hidden_dims": actor_hidden_dims,
        "activation": activation,
        "obs_normalization": actor_obs_normalization,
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
        "obs_normalization": critic_obs_normalization,
        "distribution_cfg": None,
    }

    return cfg


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # load motion file
    if args_cli.motion_file is not None:
        registry_name = "none"
        env_cfg.commands.motion.motion_file = os.path.abspath(args_cli.motion_file)
    else:
        if args_cli.registry_name is None:
            raise ValueError("Please provide either --motion_file or --registry_name")

        registry_name = args_cli.registry_name
        if ":" not in registry_name:
            registry_name += ":latest"

        import pathlib
        import wandb

        api = wandb.Api()
        artifact = api.artifact(registry_name)
        env_cfg.commands.motion.motion_file = str(pathlib.Path(artifact.download()) / "motion.npz")

    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion2"):
        if args_cli.motion_file2 is not None:
            env_cfg.commands.motion2.motion_file = os.path.abspath(args_cli.motion_file2)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # ------------------------------------------------------------
    # Convert cfg before creating runner
    # ------------------------------------------------------------
    raw_train_cfg = agent_cfg.to_dict()
    train_cfg = _upgrade_legacy_rsl_rl_cfg(raw_train_cfg)

    # dump debug cfg before runner init, so even if init fails we still have it
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    with open(os.path.join(log_dir, "params", "agent_dict_debug.txt"), "w") as f:
        pprint(train_cfg, stream=f, sort_dicts=False)

    print("\n================ FINAL TRAIN CFG ================")
    print("top-level keys:", list(train_cfg.keys()))
    print("algorithm =", train_cfg.get("algorithm", None))
    print("actor     =", train_cfg.get("actor", None))
    print("critic    =", train_cfg.get("critic", None))
    print("policy    =", train_cfg.get("policy", None))
    print("=================================================\n")

    # basic sanity checks
    assert "algorithm" in train_cfg and "class_name" in train_cfg["algorithm"], train_cfg.get("algorithm", None)
    assert "actor" in train_cfg and "class_name" in train_cfg["actor"], train_cfg.get("actor", None)
    assert "critic" in train_cfg and "class_name" in train_cfg["critic"], train_cfg.get("critic", None)

    # create runner from rsl-rl
    runner = OnPolicyRunner(
        env,
        train_cfg,
        log_dir=log_dir,
        device=agent_cfg.device,
        registry_name=registry_name,
    )

    # write git state to logs
    runner.add_git_repo_to_log(__file__)

    # save resume path before creating a new log_dir
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(env_cfg, os.path.join(log_dir, "params", "env.pkl"))
    dump_pickle(agent_cfg, os.path.join(log_dir, "params", "agent.pkl"))

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()