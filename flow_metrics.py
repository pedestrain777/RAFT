"""
RAFT Flow Metrics Calculator
计算光流的运动强度分数(S_flow)和全局可信度(conf_global)

主要功能：
1. S_flow: Top-p% flow magnitude 聚合的运动强度分数
2. conf_global: 基于前后向一致性的全局可信度
3. occ_ratio: 遮挡/越界像素比例（诊断标量）
"""

import torch
import torch.nn.functional as F
import sys
sys.path.append('core')

from utils.utils import InputPadder, bilinear_sampler, coords_grid


class FlowMetrics:
    """存储光流度量结果的类"""
    def __init__(self, s_flow, conf_global, occ_ratio):
        """
        Args:
            s_flow: [B] 运动强度分数
            conf_global: [B] 全局可信度
            occ_ratio: [B] 遮挡/越界像素比例
        """
        self.s_flow = s_flow
        self.conf_global = conf_global
        self.occ_ratio = occ_ratio


def compute_raft_metrics(
    model,
    img0,
    img1,
    iters=20,
    topk_ratio=0.2,
    consistency_sigma=1.0,
    use_resolution_norm=True
):
    """
    计算RAFT光流的度量指标
    
    Args:
        model: RAFT模型实例（已加载权重，处于eval模式）
        img0: [B, 3, H, W] float tensor，范围0-255，第一帧图像
        img1: [B, 3, H, W] float tensor，范围0-255，第二帧图像
        iters: RAFT迭代refinement次数（默认20）
        topk_ratio: 用于S_flow计算的Top-p%比例（默认0.2，即Top-20%）
        consistency_sigma: 一致性误差的尺度参数（像素单位，默认1.0）
        use_resolution_norm: 是否对S_flow进行分辨率归一化（默认True）
    
    Returns:
        FlowMetrics对象，包含：
            - s_flow: [B] 运动强度分数
            - conf_global: [B] 全局可信度
            - occ_ratio: [B] 遮挡/越界像素比例
    """
    model.eval()
    device = img0.device
    B, _, H, W = img0.shape
    
    # ========== 步骤1: 图像Padding ==========
    padder = InputPadder(img0.shape)
    img0_pad, img1_pad = padder.pad(img0, img1)
    _, _, H_pad, W_pad = img0_pad.shape
    
    # ========== 步骤2: 计算双向光流 ==========
    with torch.no_grad():
        # Forward flow: F0->1
        _, flow01_up = model(img0_pad, img1_pad, iters=iters, test_mode=True)
        
        # Backward flow: F1->0
        _, flow10_up = model(img1_pad, img0_pad, iters=iters, test_mode=True)
    
    # 移除padding
    flow01 = padder.unpad(flow01_up)  # [B, 2, H, W]
    flow10 = padder.unpad(flow10_up)  # [B, 2, H, W]
    
    # 获取实际的H和W（去除padding后）
    _, _, H_actual, W_actual = flow01.shape
    
    # ========== 步骤A: 计算运动强度分数 S_flow ==========
    # A1: 计算每像素magnitude
    u = flow01[:, 0, :, :]  # [B, H, W]
    v = flow01[:, 1, :, :]  # [B, H, W]
    mag = torch.sqrt(u**2 + v**2)  # [B, H, W]
    
    # A2: 分辨率归一化（强烈建议）
    if use_resolution_norm:
        diag = torch.sqrt(torch.tensor(H_actual**2 + W_actual**2, dtype=mag.dtype, device=device))
        mag = mag / diag
    
    # A3: Top-p% 聚合
    mag_flat = mag.view(B, -1)  # [B, H*W]
    k = max(1, int(topk_ratio * H_actual * W_actual))  # Top-k像素数
    
    # 对每个batch取top-k并求均值
    topk_values, _ = torch.topk(mag_flat, k, dim=1)  # [B, k]
    s_flow = topk_values.mean(dim=1)  # [B]
    
    # ========== 步骤B: 计算全局可信度 conf_global ==========
    # B1: 创建frame0的像素坐标网格
    coords0 = coords_grid(B, H_actual, W_actual, device)  # [B, 2, H, W] (x, y坐标)
    coords0_flat = coords0.permute(0, 2, 3, 1).reshape(B * H_actual * W_actual, 2)  # [B*H*W, 2]
    
    # B2: 用forward flow将frame0的像素映射到frame1
    flow01_flat = flow01.permute(0, 2, 3, 1).reshape(B * H_actual * W_actual, 2)  # [B*H*W, 2]
    coords1_flat = coords0_flat + flow01_flat  # [B*H*W, 2]
    
    # B3: 在frame1的映射位置采样backward flow
    coords1_grid = coords1_flat.reshape(B, H_actual, W_actual, 2)  # [B, H, W, 2]
    # bilinear_sampler输入: img [B, C, H, W], coords [B, H, W, 2]
    # flow10是[B, 2, H, W]，可以直接传入
    flow10_sampled, valid_mask = bilinear_sampler(
        flow10,  # [B, 2, H, W]
        coords1_grid,  # [B, H, W, 2]
        mask=True
    )  # flow10_sampled: [B, 2, H, W], valid_mask: [B, H, W] 或 [B, H, W, 1]
    
    # 处理valid_mask的形状（可能是[B, H, W, 1]或[B, H, W]）
    if valid_mask.dim() == 4:
        valid_mask = valid_mask.squeeze(-1)  # [B, H, W]
    
    # B4: 计算一致性误差 E(x) = ||F01(x) + F10(x')||
    flow_sum = flow01 + flow10_sampled  # [B, 2, H, W]
    E = torch.sqrt(flow_sum[:, 0]**2 + flow_sum[:, 1]**2)  # [B, H, W]
    
    # 确保E和valid_mask的形状一致
    # E: [B, H, W], valid_mask: [B, H, W] 应该都是 [B, H_actual, W_actual]
    assert E.shape == valid_mask.shape, f"形状不匹配: E {E.shape} vs valid_mask {valid_mask.shape}"
    
    # B5: 统计遮挡/越界像素比例
    occ_mask = (valid_mask < 0.99).float()  # 越界像素mask
    occ_ratio = occ_mask.mean(dim=(1, 2))  # [B]
    
    # B6: 将E(x)转换为像素级可信度 C(x) = exp(-E(x)/sigma)
    # 只对有效像素计算（越界像素设为0）
    C = torch.exp(-E / consistency_sigma) * valid_mask  # [B, H, W]
    
    # B7: 计算全局可信度（只在有效像素上平均）
    valid_pixels = valid_mask.sum(dim=(1, 2))  # [B]
    conf_global = C.sum(dim=(1, 2)) / (valid_pixels + 1e-8)  # [B]，避免除零
    
    return FlowMetrics(
        s_flow=s_flow,
        conf_global=conf_global,
        occ_ratio=occ_ratio
    )

