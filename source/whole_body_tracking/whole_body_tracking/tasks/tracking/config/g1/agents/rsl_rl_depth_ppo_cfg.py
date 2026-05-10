from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class VisionEncoderCfg:
    """视觉编码器配置（独立于 RSL-RL）"""
    enabled: bool = True
    input_channels: int = 3
    output_dim: int = 128
    encoder_type: str = "simple_cnn"  # 可选: "simple_cnn", "resnet"
    
@configclass
class DepthEncoderCfg:
    """深度编码器配置：对应 vision_encoder.py 里的 DepthCNN / PointCloudEncoder"""
    enabled: bool = True
    encoder_type: str = "cnn"      # ✅必须是 "cnn" 或 "pointnet"（ActorCriticWithVision 里就是这么判断的）
    input_channels: int = 1        # DepthCNN(input_channels=1) :contentReference[oaicite:4]{index=4}
    output_dim: int = 64           # 你想要的深度特征维度（每路相机输出 output_dim）
    num_cameras: int = 2           # ✅双机器人各一个深度相机 = 2 路
    # pointnet 用（cnn 时不需要管，但放着没坏处）
    num_points: int = 84 * 84      # PointCloudEncoder(num_points=H*W) :contentReference[oaicite:5]{index=5}


@configclass
class G1FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "g1_flat"
    empirical_normalization = True
    
    # ============ 新增：视觉编码器配置 ============
    vision_encoder = VisionEncoderCfg()
    # ============================================
    
    # ============ 新增：深度编码器配置 ============
    depth_encoder = DepthEncoderCfg()
    # ============================================
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        # ★ 移除 use_vision 等参数，改为在 train.py 中动态调整
    )
    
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


LOW_FREQ_SCALE = 0.5


@configclass
class G1FlatLowFreqPPORunnerCfg(G1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = round(self.num_steps_per_env * LOW_FREQ_SCALE)
        self.algorithm.gamma = self.algorithm.gamma ** (1 / LOW_FREQ_SCALE)
        self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)


@configclass
class G1FlatNoVisionPPORunnerCfg(G1FlatPPORunnerCfg):

    def __post_init__(self):
        super().__post_init__()
        # 禁用视觉
        # 禁用 RGB 视觉
        self.vision_encoder.enabled = False
        # （建议）也禁用深度：这个类本来就是“纯本体 baseline”
        self.depth_encoder.enabled = False
        # 减少网络复杂度
        self.policy.actor_hidden_dims = [256, 128, 64]
        self.policy.critic_hidden_dims = [256, 128, 64]
        
        
@configclass
class G1FlatDepthOnlyPPORunnerCfg(G1FlatPPORunnerCfg):
    """只用深度（双相机）的配置：RGB关掉，深度打开"""
    def __post_init__(self):
        super().__post_init__()
        self.vision_encoder.enabled = False
        self.depth_encoder.enabled = True
        self.depth_encoder.encoder_type = "cnn"
        self.depth_encoder.num_cameras = 2
