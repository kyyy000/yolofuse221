import torch
import torch.nn as nn
import torch.fft
#----------------------------------------------gemini哈吉米---------
class SimpleFuse_Test(nn.Module):
    # 仅用于敏感性分析实验
    def __init__(self, channels, out_channels=None, mode='implicit', lambda_w=0.5):
        super().__init__()
        self.mode = mode
        self.lambda_w = lambda_w
        self.conv = nn.Conv2d(channels * 2, out_channels or channels, 1)

    def forward(self, x):
        # forward: 合并两个模态特征并通过 1x1 卷积输出
        if self.mode == 'explicit':
            # 手动加权实验组
            x_out = torch.cat([x[0] * self.lambda_w, x[1] * (1 - self.lambda_w)], dim=1)
        else:
            # 你的最终版：隐式对等组
            x_out = torch.cat([x[0], x[1]], dim=1)
        return self.conv(x_out)

class HighFreqBranch(nn.Module):
    """单模态高频增强分支"""
    def __init__(self, channels, alpha=1.0, learnable=True):
        super().__init__()
        # 局部平均池化提取低频
        self.local_avg = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        
        # 可学习的高频强化系数
        init_alpha = torch.full((1, channels, 1, 1), float(alpha))
        if learnable:
            self.alpha = nn.Parameter(init_alpha)
        else:
            self.register_buffer('alpha', init_alpha)
        
        # 轻量级通道注意力门控
        rd = max(channels // 16, 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, rd, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(rd, channels, 1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 提取高频细节 (原图 - 低通)
        high_freq = x - self.local_avg(x)
        # 强化高频信号
        refined_hf = torch.abs(high_freq) * self.alpha
        # 注意力门控调制 + 残差
        return x + x * self.gate(refined_hf)


class SimpleFuse_HF(nn.Module):
    """
    高频增强融合模块 (改进版)
    特点：在 concat 前对每个模态单独做高频增强，强化边缘/纹理细节
    """
    def __init__(self, channels, out_channels=None, mode='implicit', lambda_w=0.5, alpha=1.0, learnable=True):
        super().__init__()
        self.mode = mode
        self.lambda_w = lambda_w
        
        # 为每个模态独立创建高频增强分支
        self.hf_branch_0 = HighFreqBranch(channels, alpha, learnable)
        self.hf_branch_1 = HighFreqBranch(channels, alpha, learnable)
        
        # 融合后的 1x1 卷积
        self.conv = nn.Conv2d(channels * 2, out_channels or channels, 1)

    def forward(self, x):
        # 1. 对每个模态单独做高频增强
        x0_enhanced = self.hf_branch_0(x[0])
        x1_enhanced = self.hf_branch_1(x[1])
        
        # 2. 融合策略
        if self.mode == 'explicit':
            x_out = torch.cat([x0_enhanced * self.lambda_w, x1_enhanced * (1 - self.lambda_w)], dim=1)
        else:
            x_out = torch.cat([x0_enhanced, x1_enhanced], dim=1)
        
        return self.conv(x_out)



class FFT_SimpleFuse(nn.Module):
    def __init__(self, channels, out_channels=None):
        super().__init__()
        self.out_channels = out_channels or channels
        
        # 1. 修复问题3：定义并使用频域权重学习层
        # 用于自适应学习 RGB 和 IR 的幅度融合比例
        self.freq_weight = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid()
        )
        
        # 2. 修复问题2：主干路径，确保通道匹配
        self.conv_base = nn.Conv2d(channels * 2, self.out_channels, 1)
        
        # 如果自适应增强的分支通道不对，增加一个投影层
        self.proj_fft = nn.Conv2d(channels, self.out_channels, 1) if channels != self.out_channels else nn.Identity()
        
        # 可学习的相位融合比例 (建议初始偏向 IR: 0.7)  红外的重要程度
        self.phase_ratio = nn.Parameter(torch.tensor([0.7]))   

    def forward(self, x):
        rgb, ir = x[0], x[1]

        # === 路径 A：原始拼接主干 ===
        x_cat = torch.cat([rgb, ir], dim=1)
        base_feature = self.conv_base(x_cat)

        # === 路径 B：频域自适应增强 ===
        # 1. FFT 变换（用 float32 避免 half 精度下的 cuFFT 限制）
        rgb_f = torch.fft.rfft2(rgb.float(), norm='backward')
        ir_f = torch.fft.rfft2(ir.float(), norm='backward')

        # 2. 提取幅度与相位
        amp_rgb, pha_rgb = torch.abs(rgb_f), torch.angle(rgb_f)
        amp_ir, pha_ir = torch.abs(ir_f), torch.angle(ir_f)

        # 3. 修复问题3：使用 freq_weight 学习幅度融合权重
        # 将空域特征映射到频域权重（简单近似：全局平均池化后生成权重）
        w = self.freq_weight(x_cat).mean(dim=(2, 3), keepdim=True) 
        # 将权重扩展到频域尺寸 (rfft2 的输出尺寸与空域不同，需注意)
        mixed_amp = w * amp_ir + (1 - w) * amp_rgb

        # 4. 优化建议：自适应相位融合 (pha_ir 为主)
        # 保证相位在 [-pi, pi] 之间
        mixed_pha = self.phase_ratio * pha_ir + (1 - self.phase_ratio) * pha_rgb

        # 5. 逆变换
        mixed_f = torch.polar(mixed_amp, mixed_pha)
        mixed_spatial = torch.fft.irfft2(mixed_f, s=rgb.shape[-2:], norm='backward').to(dtype=rgb.dtype)

        # === 最终融合 (修复问题 1 & 2) ===
        # 使用 proj_fft 确保残差加法通道一致
        return base_feature + self.proj_fft(mixed_spatial)

__all__ = ['SimpleFuse_Test', 'SimpleFuse_HF', 'FFT_SimpleFuse']

