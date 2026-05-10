"""视觉编码器模块"""
import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    """
    简单的 CNN 编码器（Nature DQN 风格）
    输入: (B, 3, 84, 84)（RGB）
    输出: (B, output_dim)
    """
    def __init__(
        self,
        input_channels: int = 3,
        output_dim: int = 128,
        activation: str = "relu",
    ):
        super().__init__()
        
        act_fn = nn.ReLU() if activation == "relu" else nn.ELU()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            act_fn,
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            act_fn,
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            act_fn,
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, output_dim),
            act_fn,
        )
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

# ============ 深度图CNN编码器============
class DepthCNN(nn.Module):
    """
    单通道深度图编码器（适配深度相机输出）
    输入: (B, 1, 84, 84)（单通道深度图）
    输出: (B, output_dim)
    """
    def __init__(
        self,
        input_channels: int = 1,
        output_dim: int = 128,
        activation: str = "relu",
    ):
        super().__init__()
        
        act_fn = nn.ReLU() if activation == "relu" else nn.ELU()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=8, stride=4),
            act_fn,
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            act_fn,
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            act_fn,
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, output_dim),
            act_fn,
        )
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 确保输入是单通道
        if x.shape[1] > 1:
            x = x.mean(dim=1, keepdim=True)
        return self.encoder(x)

# ============ 点云表征模块 ============
class PointCloudEncoder(nn.Module):
    """
    简化版PointNet编码器（处理从深度图转换的点云数据）
    输入: (B, num_points, 3)（点云，x/y/z坐标）
    输出: (B, output_dim)
    """
    def __init__(
        self,
        num_points: int = 84*84,  # 对应深度图分辨率
        output_dim: int = 128,
        activation: str = "relu",
    ):
        super().__init__()
        
        act_fn = nn.ReLU() if activation == "relu" else nn.ELU()
        self.num_points = num_points
        
        # 点云特征提取（MLP层）
        self.point_mlp = nn.Sequential(
            nn.Linear(3, 64),
            act_fn,
            nn.Linear(64, 128),
            act_fn,
            nn.Linear(128, 256),
            act_fn,
        )
        
        # 全局特征聚合 + 输出层
        self.global_mlp = nn.Sequential(
            nn.Linear(256, 256),
            act_fn,
            nn.Dropout(0.1),  # 防止过拟合
            nn.Linear(256, output_dim),
            act_fn,
        )
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：
        1. 点云特征提取
        2. 全局最大池化聚合特征
        3. 输出低维特征
        """
        # 确保输入形状正确 (B, num_points, 3)
        if x.shape != (x.shape[0], self.num_points, 3):
            x = x.reshape(-1, self.num_points, 3)
        
        # 点云特征提取（每个点独立提取特征）
        point_features = self.point_mlp(x)  # (B, num_points, 256)
        
        # 全局最大池化（聚合所有点的特征）
        global_features = torch.max(point_features, dim=1)[0]  # (B, 256)
        
        # 输出最终特征
        return self.global_mlp(global_features)
