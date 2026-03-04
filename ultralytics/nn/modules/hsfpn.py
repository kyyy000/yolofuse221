import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import Conv
#我们框架用到的代码

class HFP_Hybrid(nn.Module):
    """
    HS-FPN 高频感知模块 (兼容 YOLOv8/v10/v11)
    支持: 1. 手动指定 alpha (learnable=False) 
         2. 自适应学习 alpha (learnable=True)
    """
    def __init__(self, c1, c2, alpha=1.0, learnable=False, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        # 1. 自动对齐通道：如果 c1 (输入) != c2 (输出)，通过这层卷积对齐
        self.conv = Conv(c1, c2, k, s, p, g=g, act=act) 
        
        # 2. Alpha 参数化：[1, c2, 1, 1] 保证每个通道有独立的强化系数
        init_alpha = torch.full((1, c2, 1, 1), float(alpha))
        if learnable:
            self.alpha = nn.Parameter(init_alpha)
        else:
            self.register_buffer('alpha', init_alpha)

        # 3. 局部高通滤波器
        self.local_avg = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        
        # 4. 注意力门控：rd 确保 bottleneck 不会为 0
        rd = max(c2 // 16, 8) if c2 > 16 else 1
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, rd, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(rd, c2, 1, bias=False),
            nn.Sigmoid()
        )
        
        # 使用 7x7 大核空间注意力，增强边缘连续性感知
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv(x) # 首先确保通道变为 c2
        identity = x
        
        # 提取高频细节 (原图 - 低通)
        high_freq = x - self.local_avg(x)
        
        # 强化信号
        refined_hf = torch.abs(high_freq) * self.alpha
        
        # 引导注意力并残差融合
        return identity + (x * self.channel_gate(refined_hf) * self.spatial_gate(refined_hf))

class SDP_Refined(nn.Module):
    """
    空间依赖感知模块 (Final Version)
    策略：C2f 后的增强插件
    特点：
    1. 强残差连接 (Input + Output) -> 防止掉点
    2. 尺寸严格对齐 (Padding = Dilation)
    """
    def __init__(self, c1, c2, d=2):
        super().__init__()
        # 这里的 c1 通常等于 c2，因为是接在 C2f 后面
        self.conv_in = Conv(c1, c2, 1) 
        
        # 局部感知 (3x3, d=1)
        self.local_branch = nn.Conv2d(c2, c2, 3, padding=1, groups=c2)
        # 远端感知 (3x3, d=d)
        self.dist_branch = nn.Conv2d(c2, c2, 3, padding=d, dilation=d, groups=c2)
        
        self.act = nn.SiLU()
        self.proj = nn.Conv2d(c2, c2, 1)

    def forward(self, x):
        identity = x 
        x_in = self.conv_in(x)
        
        identity_size = x.shape[2:] # 尺寸保险
        
        # 分支融合：局部 + 远端
        feat = self.local_branch(x_in) + self.dist_branch(x_in)
        out = self.proj(self.act(feat))
        
        # 尺寸对齐检查
        if out.shape[2:] != identity_size:
            out = F.interpolate(out, size=identity_size, mode='nearest')
            
        # 核心：残差连接。如果 c1!=c2 (很少见)，conv_in 会处理通道，但这里主要依靠 identity 保护特征
        if identity.shape[1] == out.shape[1]:
            return identity + out
        else:
            return out # 如果通道变了就没法直接加，但在Neck设计中通常不变

__all__ = ['HFP_Hybrid','SDP_Refined']