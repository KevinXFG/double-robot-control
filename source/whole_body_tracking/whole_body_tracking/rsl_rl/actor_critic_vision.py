"""带视觉编码器的 Actor-Critic 网络"""
import torch
import torch.nn as nn
from rsl_rl.modules import ActorCritic

class ActorCriticWithVision(ActorCritic):
    """
    扩展 RSL-RL 的 ActorCritic，添加RGB+深度双视觉编码器
    
    工作流程:
        1. 接收字典格式的观测: {"policy": tensor, "camera_rgb": tensor, "camera_depth": tensor}
        2. 通过 CNN 编码RGB图像、通过深度编码器处理深度数据 -> 低维特征
        3. 拼接 [本体感觉 + RGB特征 + 深度特征]
        4. 通过原始 Actor/Critic MLP
    """
    
    is_recurrent = False
    
    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        vision_encoder_cfg=None,
        depth_encoder_cfg=None,  # ============ 深度编码器配置 ============
        **kwargs
    ):
        # 初始化RGB视觉编码器
        self.use_rgb = False
        self.vision_encoder = None
        if vision_encoder_cfg is not None and vision_encoder_cfg.get('enabled', False):
            from whole_body_tracking.rsl_rl.vision_encoder import SimpleCNN
            
            self.vision_encoder = SimpleCNN(
                input_channels=vision_encoder_cfg['input_channels'],
                output_dim=vision_encoder_cfg['output_dim'],
            )
            self.use_rgb = True
            self.rgb_feature_dim = vision_encoder_cfg['output_dim']
            print(f"[ActorCriticWithVision] RGB Encoder initialized:")
            print(f"  - Input channels: {vision_encoder_cfg['input_channels']}")
            print(f"  - Output dim: {vision_encoder_cfg['output_dim']}")
        
        # ============ 初始化深度编码器 ============
        self.use_depth = False
        self.depth_encoder = None
        self.depth_feature_dim = 0
        if depth_encoder_cfg is not None and depth_encoder_cfg.get('enabled', False):
            from whole_body_tracking.rsl_rl.vision_encoder import DepthCNN, PointCloudEncoder
            
            # 选择深度编码器类型（CNN/PointNet）
            encoder_type = depth_encoder_cfg.get('encoder_type', 'cnn')
            if encoder_type == 'cnn':
                self.depth_encoder = DepthCNN(
                    input_channels=depth_encoder_cfg.get('input_channels', 1),
                    output_dim=depth_encoder_cfg['output_dim'],
                )
            elif encoder_type == 'pointnet':
                self.depth_encoder = PointCloudEncoder(
                    num_points=depth_encoder_cfg.get('num_points', 84*84),
                    output_dim=depth_encoder_cfg['output_dim'],
                )
            else:
                raise ValueError(f"Unsupported depth encoder type: {encoder_type}")
            
            self.use_depth = True
            self.depth_feature_dim = depth_encoder_cfg['output_dim']
            print(f"[ActorCriticWithVision] Depth Encoder ({encoder_type}) initialized:")
            print(f"  - Output dim: {depth_encoder_cfg['output_dim']}")
        
        
        # 计算 actor 的输入维度：本体感觉 + (可选)RGB特征 + (可选)深度特征
        extra_actor_dim = 0
        if self.use_rgb:
            extra_actor_dim += self.rgb_feature_dim

        # 深度：可能有多路相机（例如双机器人各一台）
        self.depth_num_cams = 1
        if self.use_depth and depth_encoder_cfg is not None:
            self.depth_num_cams = int(depth_encoder_cfg.get('num_cameras', 1))
            extra_actor_dim += self.depth_feature_dim * self.depth_num_cams

        actor_obs_dim = num_actor_obs + extra_actor_dim

        # 调用父类构造函数（critic 维度保持不变，避免 wrapper 只给 critic 向量时维度不一致）
        super().__init__(
            num_actor_obs=actor_obs_dim,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            **kwargs
        )
    
    def _process_depth_data(self, depth_data: torch.Tensor, depth_type: str = 'cnn') -> torch.Tensor:
        """深度数据编码（CNN / PointNet）.
        约定：env侧已经把深度归一化到[0,1]，这里不要再做 per-image min/max。
        """
        if (not self.use_depth) or (self.depth_encoder is None):
            return torch.zeros((depth_data.shape[0], 0), device=depth_data.device)

        # depth_data: (B,H,W) or (B,1,H,W) or (B,H,W,1)
        if depth_data.dim() == 4 and depth_data.shape[-1] == 1:
            depth_data = depth_data.squeeze(-1)         # (B,H,W)
        if depth_data.dim() == 4 and depth_data.shape[1] == 1:
            depth_data = depth_data.squeeze(1)          # (B,H,W)

        depth_normalized = torch.clamp(depth_data, 0.0, 1.0)

        if depth_type == 'cnn':
            # (B,H,W) -> (B,1,H,W)
            if depth_normalized.dim() == 3:
                depth_normalized = depth_normalized.unsqueeze(1)
            return self.depth_encoder(depth_normalized)

        elif depth_type == 'pointnet':
            # (B,H,W) -> point cloud (B, H*W, 3)
            B, H, W = depth_normalized.shape
            u, v = torch.meshgrid(
                torch.arange(W, device=depth_normalized.device),
                torch.arange(H, device=depth_normalized.device),
                indexing='xy'
            )
            u = u.float() / W * 2 - 1
            v = v.float() / H * 2 - 1

            x = u * depth_normalized * 0.5
            y = v * depth_normalized * 0.5
            z = depth_normalized
            point_cloud = torch.stack([x, y, z], dim=-1).reshape(B, -1, 3)
            return self.depth_encoder(point_cloud)

        else:
            raise ValueError(f"Unsupported depth type: {depth_type}")
    
    def _process_obs(self, observations, include_vision: bool = True):
        if not isinstance(observations, dict):
            return observations

        proprioception = observations.get("policy", observations.get("proprioception", None))
        if proprioception is None:
            raise ValueError(f"Cannot find 'policy' or 'proprioception' in observations keys: {list(observations.keys())}")

        features_list = [proprioception]

    # （你现在先不用RGB，这段留着不影响）
        if include_vision and self.use_rgb and "camera_rgb" in observations:
            camera_rgb = observations["camera_rgb"]
            vision_features = self.vision_encoder(camera_rgb)
            features_list.append(vision_features)

    # ✅ depth：支持 tensor / list / dict
        if include_vision and self.use_depth and "camera_depth" in observations:
            cam_depth = observations["camera_depth"]

            depth_list = []
            if torch.is_tensor(cam_depth):
                depth_list = [cam_depth]
            elif isinstance(cam_depth, (list, tuple)):
                depth_list = list(cam_depth)
            elif isinstance(cam_depth, dict):
                for k in sorted(cam_depth.keys()):   # depth1, depth2 顺序稳定
                    depth_list.append(cam_depth[k])
            else:
                raise TypeError(f"Unsupported type for camera_depth: {type(cam_depth)}")

            expected = int(getattr(self, "depth_num_cams", 1))
            if len(depth_list) > expected:
                depth_list = depth_list[:expected]

            depth_feat_list = []
            for d in depth_list:
                depth_feat_list.append(self._process_depth_data(d, depth_type=self.depth_encoder_type))

            # 不足 expected 时补零，保证维度永远一致
            if len(depth_feat_list) < expected:
                B = proprioception.shape[0]
                missing = expected - len(depth_feat_list)
                pad = torch.zeros((B, missing * self.depth_feature_dim),
                                device=proprioception.device, dtype=proprioception.dtype)
                if len(depth_feat_list) == 0:
                    depth_feats = pad
                else:
                    depth_feats = torch.cat(depth_feat_list, dim=-1)
                    depth_feats = torch.cat([depth_feats, pad], dim=-1)
            else:
                depth_feats = torch.cat(depth_feat_list, dim=-1) if expected > 0 else torch.zeros((proprioception.shape[0], 0), device=proprioception.device)

            features_list.append(depth_feats)

        return torch.cat(features_list, dim=-1)

    
    def act(self, observations, **kwargs):
        combined_obs = self._process_obs(observations, include_vision=True)
        return super().act(combined_obs, **kwargs)

    def act_inference(self, observations):
        combined_obs = self._process_obs(observations, include_vision=True)
        return super().act_inference(combined_obs)

    def evaluate(self, critic_observations, **kwargs):
        # ✅ critic 先不吃深度（更稳，不容易和 wrapper 的 critic obs 结构冲突）
        combined_obs = self._process_obs(critic_observations, include_vision=False)
        return super().evaluate(combined_obs, **kwargs)

