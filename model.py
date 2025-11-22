import torch
import torch.nn as nn
from monai.networks.nets import ViT

class LeJEPA3D(nn.Module):
    def __init__(self, img_size=(96, 96, 96), feature_dim=256):
        super().__init__()
        
        # 1. 3D Backbone (使用 MONAI 的 ViT)
        self.backbone = ViT(
            in_channels=1,
            img_size=img_size,
            patch_size=(16, 16, 16),
            hidden_size=768,
            mlp_dim=3072,
            num_layers=12,
            num_heads=12,
            # [修复 1] 必须设为 False，否则输出的是 logits (B, 2)
            classification=False, 
            dropout_rate=0.0
        )
        
        # 2. Projector (将特征投影到用于计算 SIGReg Loss 的空间)
        self.projector = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, feature_dim)
        )
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (B, 1, 96, 96, 96)
        
        # features 输出形状通常为 (B, 768, 6, 6, 6) [即 (B, Hidden, D', H', W')]
        features = self.backbone(x) 
        
        if isinstance(features, tuple):
            features = features[0]
            
        # [修复 2] 全局平均池化 (GAP)
        # 将 3D 特征图 (B, C, D, H, W) 压缩为向量 (B, C)
        if features.dim() == 5:
            features = features.mean(dim=(2, 3, 4))
        elif features.dim() == 3: # 如果输出是 (B, N, C)
            features = features.mean(dim=1)
            
        # 现在的 features 是 (B, 768)，可以被 projector 接受了
        z = self.projector(features)
        return z