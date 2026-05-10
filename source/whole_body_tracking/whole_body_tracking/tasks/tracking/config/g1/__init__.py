import gymnasium as gym

from . import (
    agents,
    flat_env_cfg,
    flat_env_cfg_dual_depth,
    flat_env_cfg_dual_box_twostage,
    flat_env_cfg_dual_table_twostage,
)
from .student_distill_env_cfg import G1StudentDistillEnvCfg
from .student_finetune_env_cfg import G1StudentFinetuneEnvCfg


# -----------------------------------------------------------------------------
# Original single-robot / distillation tasks
# -----------------------------------------------------------------------------

gym.register(
    id="Tracking-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.G1FlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

# gym.register(
#     id="Tracking-Flat-G1-box-stage2",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": flat_env_cfg_single_twostage.G1FlatEnvCfg,
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
#     },
# )

# gym.register(
#     id="Tracking-Flat-G1-box-pretrain",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": flat_env_cfg_single_twostage.G1FlatPretrainEnvCfg,
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
#     },
# )

# gym.register(
#     id="Tracking-Flat-G1-Wo-State-Estimation-v0",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": flat_env_cfg.G1FlatWoStateEstimationEnvCfg,
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
#     },
# )

gym.register(
    id="Tracking-Flat-G1-Low-Freq-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.G1FlatLowFreqEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatLowFreqPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Tracking-Teacher-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.G1FlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1TeacherPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Tracking-Student-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1StudentDistillEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1StudentDistillationRunnerCfg",
    },
)

gym.register(
    id="Isaac-G1-Tracking-Student-Finetune",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1StudentFinetuneEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1StudentFinetunePPORunnerCfg",
    },
)


# -----------------------------------------------------------------------------
# Existing dual-robot baseline / depth-camera tasks
# -----------------------------------------------------------------------------

# gym.register(
#     id="Tracking-Flat-G1-dual",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": flat_env_cfg_dual.G1DualFlatEnvCfg,
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
#     },
# )

# gym.register(
#     id="Tracking-Flat-G1-dual-depthcamera",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": flat_env_cfg_dual_depth.G1DualFlatDepthCameraEnvCfg,
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_depth_ppo_cfg:G1FlatPPORunnerCfg",
#     },
# )


# -----------------------------------------------------------------------------
# Merged dual-object tasks: BOX / TABLE, pretrain / stage2, MLP / GRU
# -----------------------------------------------------------------------------

# ---- Box: MLP PPO ----
gym.register(
    id="Tracking-Flat-G1-dual-box-pretrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_box_twostage.G1DualBoxFlatPretrainEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Tracking-Flat-G1-dual-box-stage2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_box_twostage.G1DualBoxFlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

# ---- Table: MLP PPO ----
gym.register(
    id="Tracking-Flat-G1-dual-table-pretrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_table_twostage.G1DualTableFlatPretrainEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Tracking-Flat-G1-dual-table-stage2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_table_twostage.G1DualTableFlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

# ---- Box: GRU PPO ----
gym.register(
    id="Tracking-Flat-G1-dual-box-pretrain-gru",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_box_twostage.G1DualBoxFlatPretrainEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_gru_ppo_cfg:G1FlatGRUPPORunnerCfg",
    },
)

gym.register(
    id="Tracking-Flat-G1-dual-box-stage2-gru",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_box_twostage.G1DualBoxFlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_gru_ppo_cfg:G1FlatGRUPPORunnerCfg",
    },
)

# ---- Table: GRU PPO ----
gym.register(
    id="Tracking-Flat-G1-dual-table-pretrain-gru",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_table_twostage.G1DualTableFlatPretrainEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_gru_ppo_cfg:G1FlatGRUPPORunnerCfg",
    },
)

gym.register(
    id="Tracking-Flat-G1-dual-table-stage2-gru",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_table_twostage.G1DualTableFlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_gru_ppo_cfg:G1FlatGRUPPORunnerCfg",
    },
)


# -----------------------------------------------------------------------------
# Backward-compatible aliases for your old command names
# -----------------------------------------------------------------------------

gym.register(
    id="Tracking-Flat-G1-dual-pretrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_table_twostage.G1DualTableFlatPretrainEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Tracking-Flat-G1-dual-pretrain-gru",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg_dual_table_twostage.G1DualTableFlatPretrainEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_gru_ppo_cfg:G1FlatGRUPPORunnerCfg",
    },
)
