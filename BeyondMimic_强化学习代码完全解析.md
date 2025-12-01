# 🚀 BeyondMimic 强化学习代码完全解析

## 🎯 **1. PPO算法配置 (rsl_rl_ppo_cfg.py)**

### **核心配置类**
```python
@configclass
class G1FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 训练参数
    num_steps_per_env = 24        # 每个环境每轮收集24步
    max_iterations = 10000         # 最大训练迭代次数
    save_interval = 500            # 每500次迭代保存一次模型
    experiment_name = "g1_flat"    # 实验名称
    empirical_normalization = True # 启用经验标准化
```

### **神经网络架构**
```python
policy = RslRlPpoActorCriticCfg(
    init_noise_std=1.0,                    # 初始动作噪声标准差
    actor_hidden_dims=[512, 256, 128],     # Actor网络：512→256→128
    critic_hidden_dims=[512, 256, 128],    # Critic网络：512→256→128
    activation="elu",                       # 激活函数：ELU
)
```

### **PPO算法参数**
```python
algorithm = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,           # 价值损失系数
    use_clipped_value_loss=True,    # 使用裁剪价值损失
    clip_param=0.2,                 # PPO裁剪参数
    entropy_coef=0.005,            # 熵系数（鼓励探索）
    num_learning_epochs=5,         # 每次更新的学习轮数
    num_mini_batches=4,            # 小批量数量
    learning_rate=1.0e-3,          # 学习率
    schedule="adaptive",            # 自适应学习率调度
    gamma=0.99,                    # 折扣因子
    lam=0.95,                      # GAE-Lambda参数
    desired_kl=0.01,               # 目标KL散度
    max_grad_norm=1.0              # 梯度裁剪阈值
)
```

### **低频控制配置**
```python
LOW_FREQ_SCALE = 0.5  # 低频缩放因子

@configclass
class G1FlatLowFreqPPORunnerCfg(G1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        # 调整步数：24 * 0.5 = 12步
        self.num_steps_per_env = round(self.num_steps_per_env * LOW_FREQ_SCALE)
        # 调整折扣因子：gamma^2, lambda^2
        self.algorithm.gamma = self.algorithm.gamma ** (1 / LOW_FREQ_SCALE)
        self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)
```

---

## 🤖 **2. 机器人环境配置 (flat_env_cfg.py)**

### **G1机器人环境配置**
```python
@configclass
class G1FlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        # 设置机器人模型
        self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        
        # 设置动作缩放
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        
        # 设置锚点身体（参考坐标系）
        self.commands.motion.anchor_body = "torso_link"
        
        # 设置跟踪的身体部位
        self.commands.motion.body_names = [
            "pelvis",                    # 骨盆
            "left_hip_roll_link",        # 左髋翻滚
            "left_knee_link",            # 左膝
            "left_ankle_roll_link",      # 左踝翻滚
            "right_hip_roll_link",       # 右髋翻滚
            "right_knee_link",           # 右膝
            "right_ankle_roll_link",     # 右踝翻滚
            "torso_link",                # 躯干
            "left_shoulder_roll_link",   # 左肩翻滚
            "left_elbow_link",           # 左肘
            "left_wrist_yaw_link",       # 左腕偏航
            "right_shoulder_roll_link",  # 右肩翻滚
            "right_elbow_link",          # 右肘
            "right_wrist_yaw_link",      # 右腕偏航
        ]
```

### **无状态估计配置**
```python
@configclass
class G1FlatWoStateEstimationEnvCfg(G1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 移除需要状态估计的观测
        self.observations.policy.motion_anchor_pos_b = None  # 移除锚点位置
        self.observations.policy.base_lin_vel = None         # 移除基座线速度
```

---

## 🌍 **3. 环境主配置 (tracking_env_cfg.py)**

### **动作空间配置**
```python
@configclass
class ActionsCfg:
    """动作空间配置"""
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",           # 机器人资产名称
        joint_names=[".*"],           # 所有关节（正则表达式）
        use_default_offset=True       # 使用默认偏移
    )
```

### **观测空间配置**
```python
@configclass
class PolicyCfg(ObsGroup):
    """策略网络的观测配置"""
    
    # 运动命令（目标状态）
    command = ObsTerm(
        func=mdp.generated_commands, 
        params={"command_name": "motion"}
    )
    
    # 目标锚点位置（机器人坐标系）
    motion_anchor_pos_b = ObsTerm(
        func=mdp.motion_anchor_pos_b, 
        params={"command_name": "motion"}, 
        noise=Unoise(n_min=-0.25, n_max=0.25)  # 添加噪声
    )
    
    # 目标锚点方向
    motion_anchor_ori_b = ObsTerm(
        func=mdp.motion_anchor_ori_b, 
        params={"command_name": "motion"}, 
        noise=Unoise(n_min=-0.05, n_max=0.05)
    )
    
    # 基座线速度
    base_lin_vel = ObsTerm(
        func=mdp.base_lin_vel, 
        noise=Unoise(n_min=-0.5, n_max=0.5)
    )
    
    # 基座角速度
    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel, 
        noise=Unoise(n_min=-0.2, n_max=0.2)
    )
    
    # 关节位置（相对）
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel, 
        noise=Unoise(n_min=-0.01, n_max=0.01)
    )
    
    # 关节速度（相对）
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel, 
        noise=Unoise(n_min=-0.5, n_max=0.5)
    )
    
    # 上一步动作
    actions = ObsTerm(func=mdp.last_action)
```

### **奖励函数配置**
```python
@configclass
class RewardsCfg:
    """奖励函数配置"""
    
    # 锚点位置跟踪奖励
    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,                    # 权重0.5
        params={"command_name": "motion", "std": 0.3}
    )
    
    # 锚点方向跟踪奖励
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,                    # 权重0.5
        params={"command_name": "motion", "std": 0.4}
    )
    
    # 身体部位位置跟踪奖励
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,                    # 权重1.0
        params={"command_name": "motion", "std": 0.3}
    )
    
    # 身体部位方向跟踪奖励
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,                    # 权重1.0
        params={"command_name": "motion", "std": 0.4}
    )
    
    # 身体部位线速度跟踪奖励
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,                    # 权重1.0
        params={"command_name": "motion", "std": 1.0}
    )
    
    # 身体部位角速度跟踪奖励
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,                    # 权重1.0
        params={"command_name": "motion", "std": 3.14}
    )
    
    # 动作变化惩罚（平滑性）
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2, 
        weight=-1e-1                    # 负权重，惩罚动作变化
    )
    
    # 关节限制惩罚
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,                   # 负权重，惩罚超出限制
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
    )
    
    # 不期望接触惩罚
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,                    # 负权重，惩罚不期望接触
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    # 排除脚部和手部（允许接触）
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )
```

### **终止条件配置**
```python
@configclass
class TerminationsCfg:
    """终止条件配置"""
    
    # 超时终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    
    # 锚点位置偏差过大
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25}
    )
    
    # 锚点方向偏差过大
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={
            "asset_cfg": SceneEntityCfg("robot"), 
            "command_name": "motion", 
            "threshold": 0.8
        }
    )
    
    # 末端执行器位置偏差过大
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "left_ankle_roll_link",   # 左脚踝
                "right_ankle_roll_link",  # 右脚踝
                "left_wrist_yaw_link",    # 左手腕
                "right_wrist_yaw_link",   # 右手腕
            ],
        },
    )
```

### **域随机化配置**
```python
@configclass
class EventCfg:
    """域随机化事件配置"""
    
    # 启动时随机化
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),    # 静摩擦系数范围
            "dynamic_friction_range": (0.3, 1.2),   # 动摩擦系数范围
            "restitution_range": (0.0, 0.5),        # 恢复系数范围
            "num_buckets": 64,                       # 随机化桶数量
        },
    )
    
    # 关节默认位置随机化
    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),  # 位置分布参数
            "operation": "add",                         # 操作类型：加法
        },
    )
    
    # 重心随机化
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {
                "x": (-0.025, 0.025),   # X轴重心范围
                "y": (-0.05, 0.05),     # Y轴重心范围
                "z": (-0.05, 0.05),     # Z轴重心范围
            },
        },
    )
    
    # 间隔随机化：推机器人
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),    # 间隔时间范围
        params={"velocity_range": VELOCITY_RANGE},  # 速度范围
    )
```

---

## 🎮 **4. 运动命令系统 (commands.py)**

### **运动加载器 (MotionLoader)**
```python
class MotionLoader:
    def __init__(self, motion_file: str, body_indexes: Sequence[int], device: str = "cpu"):
        # 加载NPZ格式的运动数据
        data = np.load(motion_file)
        
        # 基本运动参数
        self.fps = data["fps"]                    # 帧率
        self.joint_pos = torch.tensor(data["joint_pos"])      # 关节位置序列
        self.joint_vel = torch.tensor(data["joint_vel"])      # 关节速度序列
        
        # 身体部位运动数据
        self._body_pos_w = torch.tensor(data["body_pos_w"])   # 身体部位位置（世界坐标系）
        self._body_quat_w = torch.tensor(data["body_quat_w"]) # 身体部位方向（四元数）
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"]) # 身体部位线速度
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"]) # 身体部位角速度
        
        self._body_indexes = body_indexes          # 身体部位索引
        self.time_step_total = self.joint_pos.shape[0]  # 总时间步数
```

### **运动命令 (MotionCommand)**
```python
class MotionCommand(CommandTerm):
    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        
        # 获取机器人引用
        self.robot: Articulation = env.scene[cfg.asset_name]
        
        # 计算锚点身体索引
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body)
        
        # 获取身体部位索引
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], 
            dtype=torch.long, 
            device=self.device
        )
        
        # 加载运动数据
        self.motion = MotionLoader(self.cfg.motion_file, self.body_indexes, device=self.device)
        
        # 时间步管理
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        
        # 相对位置和方向缓存
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0  # 初始化四元数
        
        # 误差指标
        self.metrics = {
            "error_anchor_pos": torch.zeros(self.num_envs, device=self.device),
            "error_anchor_rot": torch.zeros(self.num_envs, device=self.device),
            "error_anchor_lin_vel": torch.zeros(self.num_envs, device=self.device),
            "error_anchor_ang_vel": torch.zeros(self.num_envs, device=self.device),
            "error_body_pos": torch.zeros(self.num_envs, device=self.device),
            "error_body_rot": torch.zeros(self.num_envs, device=self.device),
            "error_joint_pos": torch.zeros(self.num_envs, device=self.device),
            "error_joint_vel": torch.zeros(self.num_envs, device=self.device),
        }
```

### **关键属性方法**
```python
@property
def command(self) -> torch.Tensor:
    """返回当前时间步的命令（观测的一部分）"""
    return torch.cat([self.joint_pos, self.joint_vel], dim=1)

@property
def joint_pos(self) -> torch.Tensor:
    """返回当前时间步的关节位置"""
    return self.motion.joint_pos[self.time_steps]

@property
def joint_vel(self) -> torch.Tensor:
    """返回当前时间步的关节速度"""
    return self.motion.joint_vel[self.time_steps]

@property
def anchor_pos_w(self) -> torch.Tensor:
    """返回锚点在世界坐标系中的位置"""
    return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

@property
def robot_anchor_pos_w(self) -> torch.Tensor:
    """返回机器人锚点在世界坐标系中的位置"""
    return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]
```

### **命令重采样**
```python
def _resample_command(self, env_ids: Sequence[int]):
    """重新采样运动命令（用于域随机化）"""
    
    # 随机选择运动阶段
    phase = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
    self.time_steps[env_ids] = (phase * (self.motion.time_step_total - 1)).long()
    
    # 获取根位置和方向
    root_pos = self.body_pos_w[:, 0].clone()
    root_ori = self.body_quat_w[:, 0].clone()
    root_lin_vel = self.body_lin_vel_w[:, 0].clone()
    root_ang_vel = self.body_ang_vel_w[:, 0].clone()
    
    # 随机化位置偏移
    range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
    
    # 应用位置和方向随机化
    root_pos[env_ids] += rand_samples[:, 0:3]
    orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
    
    # 随机化速度偏移
    range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
    root_lin_vel[env_ids] += rand_samples[:, :3]
    root_ang_vel[env_ids] += rand_samples[:, 3:]
    
    # 随机化关节位置
    joint_pos = self.joint_pos.clone()
    joint_vel = self.joint_vel.clone()
    joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
    
    # 应用关节限制
    soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
    joint_pos[env_ids] = torch.clip(
        joint_pos[env_ids], 
        soft_joint_pos_limits[:, :, 0], 
        soft_joint_pos_limits[:, :, 1]
    )
    
    # 写入仿真器
    self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
    self.robot.write_root_state_to_sim(
        torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
        env_ids=env_ids,
    )
```

---

## 🎯 **5. 奖励函数实现 (rewards.py)**

### **位置误差奖励**
```python
def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """锚点位置误差奖励（指数衰减）"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 计算位置误差的平方和
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    
    # 指数衰减奖励：exp(-error / std^2)
    return torch.exp(-error / std**2)

def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """身体部位相对位置误差奖励"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 获取指定身体部位的索引
    body_indexes = _get_body_indexes(command, body_names)
    
    # 计算相对位置误差
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), 
        dim=-1
    )
    
    # 返回指数衰减奖励
    return torch.exp(-error.mean(-1) / std**2)
```

### **方向误差奖励**
```python
def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """锚点方向误差奖励"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 使用四元数误差计算
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    
    # 指数衰减奖励
    return torch.exp(-error / std**2)
```

### **速度误差奖励**
```python
def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """身体部位线速度误差奖励"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    body_indexes = _get_body_indexes(command, body_names)
    
    # 计算线速度误差
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), 
        dim=-1
    )
    
    return torch.exp(-error.mean(-1) / std**2)
```

### **接触奖励**
```python
def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """脚部接触时间奖励"""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # 计算首次离地时间
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    
    # 获取最后接触时间
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    
    # 奖励接触时间小于阈值的脚部
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward
```

---

## 👁️ **6. 观测函数实现 (observations.py)**

### **机器人状态观测**
```python
def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """机器人锚点方向（世界坐标系）"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 将四元数转换为旋转矩阵，取前两列（减少维度）
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)

def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """机器人锚点线速度"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)

def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """机器人身体部位位置（机器人坐标系）"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    num_bodies = len(command.cfg.body_names)
    
    # 计算相对于锚点的位置
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    
    return pos_b.view(env.num_envs, -1)
```

### **运动命令观测**
```python
def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """目标锚点位置（机器人坐标系）"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 计算目标位置相对于机器人锚点的位置
    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    
    return pos.view(env.num_envs, -1)
```

---

## ⚠️ **7. 终止条件实现 (terminations.py)**

### **位置偏差终止**
```python
def bad_anchor_pos(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """锚点位置偏差过大终止"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 计算位置偏差的范数
    return torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > threshold

def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """仅Z轴位置偏差过大终止"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 只检查Z轴位置偏差
    return torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > threshold
```

### **方向偏差终止**
```python
def bad_anchor_ori(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, threshold: float
) -> torch.Tensor:
    """锚点方向偏差过大终止"""
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 计算重力在目标方向上的投影
    motion_projected_gravity_b = math_utils.quat_rotate_inverse(
        command.anchor_quat_w, asset.data.GRAVITY_VEC_W
    )
    
    # 计算重力在机器人方向上的投影
    robot_projected_gravity_b = math_utils.quat_rotate_inverse(
        command.robot_anchor_quat_w, asset.data.GRAVITY_VEC_W
    )
    
    # 检查Z轴投影差异
    return (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > threshold
```

---

## 🔄 **8. 域随机化实现 (events.py)**

### **关节位置随机化**
```python
def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """随机化关节默认位置（模拟校准误差）"""
    
    asset: Articulation = env.scene[asset_cfg.name]
    
    # 保存标称值用于导出
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])
    
    # 解析环境ID
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    
    # 解析关节索引
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)
    
    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        
        # 应用随机化操作
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, 
            operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]
        
        # 更新关节位置
        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos
        
        # 更新动作偏移
        env.action_manager.get_term("joint_pos")._offset[env_ids, joint_ids] = pos
```

### **重心随机化**
```python
def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """随机化刚体重心"""
    
    asset: Articulation = env.scene[asset_cfg.name]
    
    # 解析环境ID
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()
    
    # 解析身体索引
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")
    
    # 采样随机重心值
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu"
    ).unsqueeze(1)
    
    # 获取当前重心
    coms = asset.root_physx_view.get_coms().clone()
    
    # 随机化重心
    coms[:, body_ids, :3] += rand_samples
    
    # 设置新的重心
    asset.root_physx_view.set_coms(coms, env_ids)
```

---

## 🚀 **9. 训练脚本 (train.py)**

### **主训练函数**
```python
@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """使用RSL-RL训练智能体"""
    
    # 覆盖配置参数
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    
    # 设置环境种子
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    
    # 加载运动文件
    if args_cli.motion_file is not None:
        # 使用本地NPZ文件
        registry_name = "none"
        env_cfg.commands.motion.motion_file = os.path.abspath(args_cli.motion_file)
    else:
        # 从WandB注册表加载
        if args_cli.registry_name is None:
            raise ValueError("Please provide either --motion_file or --registry_name")
        registry_name = args_cli.registry_name
        if ":" not in registry_name:
            registry_name += ":latest"
        
        import wandb
        api = wandb.Api()
        artifact = api.artifact(registry_name)
        env_cfg.commands.motion.motion_file = str(pathlib.Path(artifact.download()) / "motion.npz")
    
    # 指定日志目录
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    
    # 创建日志子目录
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    
    # 创建Isaac环境
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    
    # 视频录制包装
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
    
    # 转换为单智能体实例
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    # 包装为RSL-RL环境
    env = RslRlVecEnvWrapper(env)
    
    # 创建RSL-RL运行器
    runner = OnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device, registry_name=registry_name
    )
    
    # 添加Git信息到日志
    runner.add_git_repo_to_log(__file__)
    
    # 恢复检查点
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)
    
    # 保存配置到日志目录
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)
    
    # 开始训练
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    
    # 关闭环境
    env.close()
```

---

## 🤖 **10. 机器人配置 (g1.py)**

### **动作缩放计算**
```python
G1_ACTION_SCALE = {}
for a in G1_CYLINDER_CFG.actuators.values():
    e = a.effort_limit_sim      # 力矩限制
    s = a.stiffness            # 刚度
    names = a.joint_names_expr  # 关节名称
    
    # 处理标量值
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    
    # 计算动作缩放：0.25 * 力矩限制 / 刚度
    for n in names:
        if n in e and n in s and s[n]:
            G1_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
```

### **执行器配置**
```python
actuators={
    "legs": ImplicitActuatorCfg(
        joint_names_expr=[
            ".*_hip_yaw_joint",    # 髋关节偏航
            ".*_hip_roll_joint",   # 髋关节翻滚
            ".*_hip_pitch_joint",  # 髋关节俯仰
            ".*_knee_joint",       # 膝关节
        ],
        effort_limit_sim={
            ".*_hip_yaw_joint": 88.0,    # 力矩限制
            ".*_hip_roll_joint": 139.0,
            ".*_hip_pitch_joint": 88.0,
            ".*_knee_joint": 139.0,
        },
        velocity_limit_sim={
            ".*_hip_yaw_joint": 32.0,    # 速度限制
            ".*_hip_roll_joint": 20.0,
            ".*_hip_pitch_joint": 32.0,
            ".*_knee_joint": 20.0,
        },
        stiffness={
            ".*_hip_pitch_joint": STIFFNESS_7520_14,  # 刚度
            ".*_hip_roll_joint": STIFFNESS_7520_22,
            ".*_hip_yaw_joint": STIFFNESS_7520_14,
            ".*_knee_joint": STIFFNESS_7520_22,
        },
        damping={
            ".*_hip_pitch_joint": DAMPING_7520_14,    # 阻尼
            ".*_hip_roll_joint": DAMPING_7520_22,
            ".*_hip_yaw_joint": DAMPING_7520_14,
            ".*_knee_joint": DAMPING_7520_22,
        },
        armature={
            ".*_hip_pitch_joint": ARMATURE_7520_14,   # 电枢
            ".*_hip_roll_joint": ARMATURE_7520_22,
            ".*_hip_yaw_joint": ARMATURE_7520_14,
            ".*_knee_joint": ARMATURE_7520_22,
        },
    ),
    # ... 其他执行器配置
}
```

---

## 🏗️ **代码架构总结**

### **1. 配置层次**
- **算法配置**：PPO参数、网络结构
- **环境配置**：机器人、观测、动作、奖励
- **机器人配置**：物理参数、执行器特性

### **2. MDP组件**
- **状态空间**：机器人状态 + 运动命令
- **动作空间**：关节位置控制
- **奖励函数**：多目标跟踪奖励
- **终止条件**：安全性和性能约束

### **3. 训练流程**
- **环境创建**：Isaac Sim + 机器人模型
- **数据收集**：并行环境采样
- **策略更新**：PPO算法优化
- **模型保存**：检查点管理

### **4. 关键技术**
- **域随机化**：提高泛化能力
- **动作缩放**：物理约束适配
- **相对坐标系**：运动跟踪精度
- **指数奖励**：平滑的奖励信号

---

## 📚 **总结**

这个强化学习系统通过精心设计的MDP、奖励函数和训练策略，能够训练出高质量的人形机器人运动跟踪策略。系统的主要特点包括：

1. **完整的PPO实现**：包含所有必要的超参数和网络配置
2. **丰富的观测空间**：涵盖机器人状态、运动命令和环境信息
3. **多目标奖励函数**：平衡位置、方向、速度等多个跟踪目标
4. **强大的域随机化**：提高策略的鲁棒性和泛化能力
5. **模块化设计**：易于扩展和定制不同的机器人配置

该系统为仿真到现实部署奠定了坚实基础，通过高质量的仿真训练，能够产生在真实环境中表现良好的控制策略。 