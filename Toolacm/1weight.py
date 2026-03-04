import torch
import os
import matplotlib.pyplot as plt

def analyze_and_plot_weights(model_path, save_name="weights_analysis.png"):
    if not os.path.exists(model_path):
        print(f"❌ 未找到模型文件: {model_path}")
        return

    print(f"📊 正在提取模型权重并生成图表...")
    # ckpt = torch.load(model_path, map_location='cpu')
    # 加上 weights_only=False 即可跳过安全检查
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = ckpt['model'].state_dict() if 'model' in ckpt else ckpt

    layers = []
    phase_vals = []
    hfp_alphas = []

    for name, param in state_dict.items():
        # 1. 提取 FFT 相位占比 (IR 占比)
        if 'phase_ratio' in name:
            layer_idx = name.split('.')[1]
            layers.append(f"P{layer_idx}_FFT")
            phase_vals.append(param.item())
        
        # 2. 提取 HFP Alpha 系数
        if 'alpha' in name and 'phase' not in name and 'fft' not in name:
            layer_idx = name.split('.')[1]
            hfp_alphas.append((f"P{layer_idx}_HFP", param.mean().item()))

    # --- 绘图逻辑 ---
    plt.figure(figsize=(10, 6))
    
    # 绘制 FFT 相位权重 (Bar 1)
    if phase_vals:
        x_fft = range(len(phase_vals))
        plt.bar(x_fft, phase_vals, color='royalblue', alpha=0.7, label='FFT Phase Ratio (IR Focus)')
        for i, v in enumerate(phase_vals):
            plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')

    # 绘制 HFP Alpha 权重 (Bar 2)
    if hfp_alphas:
        names_hfp = [x[0] for x in hfp_alphas]
        vals_hfp = [x[1] for x in hfp_alphas]
        x_hfp = range(len(phase_vals), len(phase_vals) + len(vals_hfp))
        plt.bar(x_hfp, vals_hfp, color='crimson', alpha=0.7, label='HFP Alpha Intensity')
        for i, v in enumerate(vals_hfp):
            plt.text(i + len(phase_vals), v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')

    # 图表装饰
    plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Baseline (0.5)')
    plt.ylim(0, 1.1)
    plt.ylabel('Weight Value (0.0 - 1.0)')
    plt.title('DEYOLO Multi-Modal Feature Weight Analysis')
    plt.xticks(list(range(len(phase_vals) + len(hfp_alphas))), 
               [f"Layer_{n.split('_')[0]}" for n in layers] + [n for n in names_hfp])
    plt.legend(loc='upper right')
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_name)
    print(f"✅ 图表已保存至: {os.getcwd()}/{save_name}")
    plt.show()

if __name__ == "__main__":
    # 替换为你实际的权重路径
    analyze_and_plot_weights("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyobbDNight32/0simhf_sdp2_obb5/weights/best.pt")