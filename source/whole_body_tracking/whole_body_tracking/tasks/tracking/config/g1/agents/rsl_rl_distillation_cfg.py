# Copyright (c) 2025, BeyondMimic Project
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from isaaclab.utils import configclass

# ✅ 和原来的 PPO 配置保持一致：runner/ppo 算法都用 isaaclab_rl 这一套
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCfg,
    RslRlPpoAlgorithmCfg,
)

# ✅ 只有“蒸馏相关”的组件来自 isaaclab_rl_lab
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationStudentTeacherCfg,
)


@configclass
class G1TeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """教师策略PPO训练配置（包含特权信息）"""

    # 训练参数
    num_steps_per_env = 24
    max_iterations = 4000
    save_interval = 500
    experiment_name = "g1_teacher"
    empirical_normalization = True

    # 策略网络（教师：较大网络 + 特权观测）
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[1024, 512, 256],
        critic_hidden_dims=[1024, 512, 256],
        activation="elu",
    )

    # PPO 算法参数
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1StudentDistillationRunnerCfg(RslRlOnPolicyRunnerCfg):
    """学生策略蒸馏训练配置

    注意：这里的 policy/algorithm 是“蒸馏版”的。
    要真正用它训练，需要一个支持 Distillation 的 OnPolicyRunner，
    不能再用普通 rsl_rl.runners.OnPolicyRunner。
    """

    # 训练参数
    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 200
    experiment_name = "g1_student_distill"

    # 教师-学生网络配置
    policy = RslRlDistillationStudentTeacherCfg(
        # 学生网络
        student_hidden_dims=[512, 256, 128],
        student_obs_normalization=True,
        # 教师网络
        teacher_hidden_dims=[1024, 512, 256],
        teacher_obs_normalization=True,
        # 共享参数
        init_noise_std=0.1,
        activation="elu",
    )

    # 蒸馏算法配置
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=5,
        learning_rate=1.0e-3,
        gradient_length=24,  # 与 num_steps_per_env 一致
        max_grad_norm=1.0,
        optimizer="adam",
        loss_type="mse",
    )


@configclass
class G1StudentFinetunePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """学生策略微调配置（加入锚点信息等任务奖励）"""

    # 训练参数
    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 200
    experiment_name = "g1_student_finetune"
    empirical_normalization = True

    # 策略网络
    policy = RslRlPpoActorCfg(
        init_noise_std=0.5,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )

    # PPO 算法参数
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
