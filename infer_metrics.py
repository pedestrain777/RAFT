"""
RAFT Flow Metrics Inference Script
单独验证脚本：输入两张图像，打印S_flow/conf_global/occ_ratio
"""

import sys
sys.path.append('core')

import argparse
import torch
import numpy as np
from PIL import Image

from raft import RAFT
from flow_metrics import compute_raft_metrics


def load_image(imfile, device='cuda'):
    """
    加载图像并转换为模型输入格式
    
    Args:
        imfile: 图像文件路径
        device: 设备 ('cuda' 或 'cpu')
    
    Returns:
        [1, 3, H, W] float tensor，范围0-255
    """
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()  # [3, H, W]
    return img[None].to(device)  # [1, 3, H, W]


def main():
    parser = argparse.ArgumentParser(description='RAFT Flow Metrics Inference')
    parser.add_argument('--model', type=str, required=True, help='RAFT模型权重路径')
    parser.add_argument('--img0', type=str, required=True, help='第一帧图像路径')
    parser.add_argument('--img1', type=str, required=True, help='第二帧图像路径')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    parser.add_argument('--iters', type=int, default=20, help='RAFT迭代次数')
    parser.add_argument('--topk_ratio', type=float, default=0.2, help='Top-p%比例 (默认0.2)')
    parser.add_argument('--consistency_sigma', type=float, default=1.0, 
                       help='一致性误差尺度参数 (默认1.0像素)')
    parser.add_argument('--small', action='store_true', help='使用small模型')
    parser.add_argument('--mixed_precision', action='store_true', help='使用混合精度')
    parser.add_argument('--alternate_corr', action='store_true', 
                       help='使用高效相关性实现')
    
    args = parser.parse_args()
    
    # 检查设备
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA不可用，切换到CPU")
        args.device = 'cpu'
    
    device = torch.device(args.device)
    
    # ========== 加载模型 ==========
    print(f"加载模型: {args.model}")
    
    # 创建模型参数对象（使用argparse.Namespace或可检查键的类）
    # RAFT模型期望args对象可以检查键，如 'dropout' not in args
    import argparse as ap
    model_args = ap.Namespace(
        small=args.small,
        mixed_precision=args.mixed_precision,
        alternate_corr=args.alternate_corr
    )
    model = torch.nn.DataParallel(RAFT(model_args))
    
    # 加载权重
    map_location = 'cpu' if args.device == 'cpu' else 'cuda'
    state_dict = torch.load(args.model, map_location=map_location)
    model.load_state_dict(state_dict)
    
    model = model.module
    model.to(device)
    model.eval()
    
    print(f"模型加载完成 (设备: {device})")
    
    # ========== 加载图像 ==========
    print(f"\n加载图像:")
    print(f"  图像0: {args.img0}")
    print(f"  图像1: {args.img1}")
    
    img0 = load_image(args.img0, device)
    img1 = load_image(args.img1, device)
    
    _, _, H, W = img0.shape
    print(f"  图像尺寸: {W}x{H}")
    
    # ========== 计算度量指标 ==========
    print(f"\n计算光流度量指标...")
    print(f"  迭代次数: {args.iters}")
    print(f"  Top-p%比例: {args.topk_ratio*100:.1f}%")
    print(f"  一致性sigma: {args.consistency_sigma}")
    
    metrics = compute_raft_metrics(
        model=model,
        img0=img0,
        img1=img1,
        iters=args.iters,
        topk_ratio=args.topk_ratio,
        consistency_sigma=args.consistency_sigma,
        use_resolution_norm=True
    )
    
    # ========== 打印结果 ==========
    print("\n" + "="*60)
    print("光流度量结果:")
    print("="*60)
    print(f"  运动强度分数 (S_flow):     {metrics.s_flow[0].item():.6f}")
    print(f"  全局可信度 (conf_global):  {metrics.conf_global[0].item():.6f}")
    print(f"  遮挡比例 (occ_ratio):      {metrics.occ_ratio[0].item():.6f} ({metrics.occ_ratio[0].item()*100:.2f}%)")
    print("="*60)
    
    # 结果解释
    print("\n结果解释:")
    print(f"  - S_flow: 值越大表示运动越剧烈（已归一化到图像对角线）")
    print(f"  - conf_global: 值接近1表示光流估计可信度高，接近0表示可信度低")
    print(f"  - occ_ratio: 值越大表示遮挡/越界像素越多（>0.3可能需要关注）")
    
    # 建议阈值提示
    print("\n建议阈值参考:")
    print(f"  - S_flow > 0.01: 可能有显著运动")
    print(f"  - conf_global > 0.7: 光流估计较为可靠")
    print(f"  - occ_ratio < 0.2: 遮挡较少，适合使用")


if __name__ == '__main__':
    main()

