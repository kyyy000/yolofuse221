import torch
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# 1. 环境准备：确保能加载自定义的 HFP_Hybrid 等模块
sys.path.append(os.getcwd()) 

def extract_and_visualize_alpha(model_path, layer_index=28):
    print(f"正在加载权重文件: {model_path}")
    
    try:
        # 2. 解决 PyTorch 2.6+ 权重加载安全限制 (weights_only=False)
        # 同时 map_location='cpu' 确保在没有 GPU 的环境下也能运行
        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # 兼容处理：有些 checkpoint 字典键名为 'model'，有些直接就是模型
        model = ckpt['model'] if 'model' in ckpt else ckpt
        
        # 3. 定位 HFP_Hybrid 层
        if layer_index >= len(model.model):
            print(f"错误: 索引 {layer_index} 超出模型层数范围。")
            return
            
        target_layer = model.model[layer_index]
        
        # 检查是否有 alpha 参数
        if not hasattr(target_layer, 'alpha'):
            print(f"错误: 在第 {layer_index} 层未找到 'alpha' 参数。")
            print("该层的组件类型为:", type(target_layer))
            return

        # 4. 提取数据
        # alpha 形状为 [1, 512, 1, 1]，转为一维数组
        alpha_values = target_layer.alpha.detach().cpu().numpy().flatten()
        channels = np.arange(len(alpha_values))

        # 5. 打印统计信息
        print("\n" + "="*30)
        print(f"层索引 {layer_index} (HFP_Hybrid) 统计结果:")
        print(f"通道数: {len(alpha_values)}")
        print(f"平均 Alpha: {np.mean(alpha_values):.4f}")
        print(f"最大 Alpha: {np.max(alpha_values):.4f} (最活跃通道)")
        print(f"最小 Alpha: {np.min(alpha_values):.4f} (被抑制通道)")
        print(f"中位数: {np.median(alpha_values):.4f}")
        print("="*30 + "\n")

        # 6. 可视化分布图
        plt.figure(figsize=(12, 6))
        
        # 绘制折线图，观察通道间的波动
        plt.subplot(1, 2, 1)
        plt.plot(channels, alpha_values, color='steelblue', alpha=0.8)
        plt.axhline(y=1.0, color='red', linestyle='--', label='Baseline (1.0)')
        plt.title(f'Alpha Values per Channel (Layer {layer_index})')
        plt.xlabel('Channel Index')
        plt.ylabel('Weight Value')
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()

        # 绘制直方图，观察分布密集度
        plt.subplot(1, 2, 2)
        plt.hist(alpha_values, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        plt.title('Alpha Distribution Histogram')
        plt.xlabel('Value')
        plt.ylabel('Frequency')

        plt.tight_layout()
        save_path = f"alpha_analysis_layer_{layer_index}.png"
        plt.savefig(save_path)
        print(f"分析图表已保存至: {save_path}")
        plt.show()

    except Exception as e:
        print(f"运行出错: {e}")
        print("\n提示：请确保在项目根目录下运行此脚本，且 HFP_Hybrid 类已正确定义。")

if __name__ == "__main__":
    # 更新为你提供的最新路径
    MY_MODEL_PATH = '/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyobbDNight/3.0sim_hdpad_sdp_obb/weights/best.pt'
    
    # 按照你之前的 YAML 配置，HFP_Hybrid 依然在第 28 层
    extract_and_visualize_alpha(MY_MODEL_PATH, layer_index=28)