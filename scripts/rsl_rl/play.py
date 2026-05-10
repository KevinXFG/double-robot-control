"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import copy
import os
import pathlib
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to local motion npz (overrides wandb_path)")
parser.add_argument("--motion_file2", type=str, default=None, help="Path to local motion npz for robot2 (dual)")
parser.add_argument("--model_path", type=str, default=None, help="Direct path to model checkpoint file (.pt)")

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

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx


def _upgrade_legacy_rsl_rl_cfg(train_cfg: dict) -> dict:
    """Convert old-style policy cfg to new actor/critic cfg for newer rsl_rl."""
    cfg = copy.deepcopy(train_cfg)

    cfg.setdefault("algorithm", {})
    if isinstance(cfg["algorithm"], dict):
        cfg["algorithm"].setdefault("class_name", "PPO")

    # already new-style
    if "actor" in cfg and "critic" in cfg:
        if isinstance(cfg["actor"], dict):
            cfg["actor"].setdefault("class_name", "MLPModel")
            cfg["actor"].setdefault("obs_normalization", False)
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

    # old-style policy -> actor / critic
    policy = cfg.get("policy", None)
    if policy is None:
        raise KeyError(
            f"train_cfg has neither actor/critic nor policy. keys={list(cfg.keys())}"
        )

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


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # specify directory for logging experiments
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
        if art is None:
            print("[WARN] No model artifact found in the run.")
        else:
            env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")
    else:
        if args_cli.motion_file is not None:
            env_cfg.commands.motion.motion_file = args_cli.motion_file

        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion2"):
            if args_cli.motion_file2 is not None:
                env_cfg.commands.motion2.motion_file = args_cli.motion_file2

        if args_cli.model_path is not None:
            resume_path = args_cli.model_path
            print(f"[INFO]: Loading model checkpoint from direct path: {resume_path}")
        else:
            print(f"[INFO] Loading experiment from directory: {log_root_path}")
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    log_dir = os.path.dirname(resume_path)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RslRlVecEnvWrapper(env)

    # fix cfg compatibility for newer rsl_rl
    raw_train_cfg = agent_cfg.to_dict()
    train_cfg = _upgrade_legacy_rsl_rl_cfg(raw_train_cfg)

    ppo_runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx if possible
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
    timestep = 0

    while simulation_app.is_running():
        with torch.inference_mode():
            actions = policy(obs)
            step_out = env.step(actions)

            if len(step_out) == 4:
                obs, rew, dones, infos = step_out
            else:
                obs, rew, terminated, truncated, infos = step_out
                dones = terminated | truncated

            if torch.any(dones) if torch.is_tensor(dones) else dones.any():
                obs, _ = env.reset()

        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()