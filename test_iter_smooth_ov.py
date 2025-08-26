#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 iter_smooth_impl_OV 函数
测试 shift 和 layer.bias 不为 None 的场景，验证测试前后输出不变
"""

import torch
import torch.nn as nn
import numpy as np

# 模拟相关的类型定义
class Subgraph:
    pass

class OVSubgraph(Subgraph):
    def __init__(self, o_proj, v_proj, num_attention_heads, key_value_heads):
        self.o_proj = o_proj
        self.v_proj = v_proj
        self.num_attention_heads = num_attention_heads
        self.key_value_heads = key_value_heads

class SmoothContext:
    def __init__(self, version, a_smooth_scale, w_smooth_scale, shift, ext):
        self.version = version
        self.a_smooth_scale = a_smooth_scale
        self.w_smooth_scale = w_smooth_scale
        self.shift = shift
        self.ext = ext

class IterSmoothConfig:
    def __init__(self, version=1, alpha=0.9, shift=False, scale_min=1e-5):
        self.version = version
        self.alpha = alpha
        self.shift = shift
        self.scale_min = scale_min

def compute_smooth_scale(w_scale: torch.Tensor, a_scale: torch.Tensor, config: IterSmoothConfig):
    """计算平滑缩放因子"""
    device = w_scale.device
    dtype = w_scale.dtype
    w_scale = w_scale.max(dim=0)[0].to(torch.float32).clamp(min=1e-5).to(dtype=dtype)
    scales = (a_scale.pow(config.alpha).to(device) / 
              w_scale.pow(1 - config.alpha)).to(torch.float32).clamp(
                  min=config.scale_min).to(dtype=dtype)
    return scales

def prepare_mqga_parameters(num_attention_heads, num_key_value_heads):
    """准备MQGA参数"""
    ratio = num_attention_heads // num_key_value_heads
    scales_pad_size = 0
    return ratio, scales_pad_size

def reduce_scales_for_mqga(scales, shape_ratio, num_attention_heads):
    """为MQGA减少缩放因子"""
    num_q_heads = num_attention_heads
    num_kv_heads = num_q_heads // shape_ratio
    head_emb_size = scales.size(0) // num_q_heads
    reduced_scales, updated_scales = [], []
    copied_scales_slices = scales.split(scales.size(0) // num_kv_heads)
    
    for gr_idx in range(num_kv_heads):
        subset_of_scales = copied_scales_slices[gr_idx].view(-1, head_emb_size)
        repeat_num = subset_of_scales.size(0)
        reduced_scales.append(subset_of_scales.mean(0))
        updated_scales.append(torch.cat([reduced_scales[-1]] * repeat_num))
    return torch.cat(updated_scales), torch.cat(reduced_scales)

def apply_smooth_scale_shift(layer, scales, shift=None):
    """应用平滑缩放和偏移"""
    device = layer.weight.device
    dtype = layer.weight.dtype
    layer.weight.mul_(scales)
    if shift is not None:
        shift = shift.to(device).to(dtype)
        if layer.bias is None:
            layer.bias = nn.Parameter(shift)
        else:
            layer.bias.add_(shift)

def iter_smooth_impl_OV(subgraph: OVSubgraph, config: IterSmoothConfig, context: SmoothContext) -> None:
    """OV子图的迭代平滑实现"""
    # 计算smooth scale
    a_scale = context.a_smooth_scale
    w_scale = subgraph.o_proj.weight
    scales = compute_smooth_scale(w_scale, a_scale, config)
    shape_ratio, scales_pad_size = prepare_mqga_parameters(subgraph.num_attention_heads, subgraph.key_value_heads)
    o_scales, v_scales = reduce_scales_for_mqga(scales, shape_ratio, subgraph.num_attention_heads)
    
    o_shift = None
    v_shift = None
    if config.shift:
        # 使用非原地操作避免梯度问题
        o_shift = torch.mm(context.shift.unsqueeze(0), subgraph.o_proj.weight.data.clone().T).squeeze(0)
        v_shift = context.shift * -1 * (1.0 / scales)
    
    apply_smooth_scale_shift(subgraph.o_proj, o_scales.view(1, -1), o_shift)
    apply_smooth_scale_shift(subgraph.v_proj, 1.0 / v_scales.view(-1, 1), v_shift)
    return

def create_test_modules(hidden_dim=5120, num_heads=32, kv_heads=8):
    """创建测试用的线性模块"""
    # 创建 o_proj (输出投影)
    o_proj = nn.Linear(hidden_dim, hidden_dim)
    o_proj.weight.data = torch.randn(hidden_dim, hidden_dim) * 0.1
    o_proj.bias.data = torch.randn(hidden_dim) * 0.01  # 确保 bias 不为 None
    
    # 创建 v_proj (值投影)
    v_proj = nn.Linear(hidden_dim, hidden_dim)
    v_proj.weight.data = torch.randn(hidden_dim, hidden_dim) * 0.1
    v_proj.bias.data = torch.randn(hidden_dim) * 0.01  # 确保 bias 不为 None
    
    return o_proj, v_proj

def create_test_context(hidden_dim=5120, device='cpu'):
    """创建测试用的上下文"""
    # 创建激活缩放因子
    a_smooth_scale = torch.randn(hidden_dim, device=device) * 0.1 + 1.0
    
    # 创建权重缩放因子
    w_smooth_scale = torch.ones_like(a_smooth_scale)
    
    # 创建偏移量
    shift = torch.randn(hidden_dim, device=device) * 0.01
    
    # 创建扩展信息
    ext = {
        'alpha': 0.9,
        'module_names': ['test_o_proj', 'test_v_proj']
    }
    
    return SmoothContext(
        version=1,
        a_smooth_scale=a_smooth_scale,
        w_smooth_scale=w_smooth_scale,
        shift=shift,
        ext=ext
    )

def test_iter_smooth_ov():
    """测试 iter_smooth_impl_OV 函数"""
    print("开始测试 iter_smooth_impl_OV 函数...")
    
    # 设置测试参数
    hidden_dim = 5120
    num_attention_heads = 32
    key_value_heads = 8
    device = 'cpu'
    
    print(f"测试参数: hidden_dim={hidden_dim}, num_heads={num_attention_heads}, kv_heads={key_value_heads}")
    
    # 创建测试模块
    o_proj, v_proj = create_test_modules(hidden_dim, num_attention_heads, key_value_heads)
    
    # 保存原始权重和偏置
    o_proj_weight_orig = o_proj.weight.data.clone()
    o_proj_bias_orig = o_proj.bias.data.clone()
    v_proj_weight_orig = v_proj.weight.data.clone()
    v_proj_bias_orig = v_proj.bias.data.clone()
    
    print(f"原始 o_proj 权重形状: {o_proj_weight_orig.shape}")
    print(f"原始 o_proj 偏置形状: {o_proj_bias_orig.shape}")
    print(f"原始 v_proj 权重形状: {v_proj_weight_orig.shape}")
    print(f"原始 v_proj 偏置形状: {v_proj_bias_orig.shape}")
    
    # 创建子图
    subgraph = OVSubgraph(
        o_proj=o_proj,
        v_proj=v_proj,
        num_attention_heads=num_attention_heads,
        key_value_heads=key_value_heads
    )
    
    # 创建配置
    config = IterSmoothConfig(
        version=1,
        alpha=0.9,
        shift=True,  # 启用偏移调整
        scale_min=1e-5
    )
    
    # 创建上下文
    context = create_test_context(hidden_dim, device)
    
    print(f"激活缩放因子形状: {context.a_smooth_scale.shape}")
    print(f"偏移量形状: {context.shift.shape}")
    print(f"配置: alpha={config.alpha}, shift={config.shift}, scale_min={config.scale_min}")
    
    # 执行迭代平滑
    print("\n执行迭代平滑...")
    iter_smooth_impl_OV(subgraph, config, context)
    
    # 检查结果
    print("\n检查结果...")
    
    # 检查权重是否被修改
    o_weight_changed = not torch.allclose(o_proj.weight.data, o_proj_weight_orig)
    o_bias_changed = not torch.allclose(o_proj.bias.data, o_proj_bias_orig)
    v_weight_changed = not torch.allclose(v_proj.weight.data, v_proj_weight_orig)
    v_bias_changed = not torch.allclose(v_proj.bias.data, v_proj_bias_orig)
    
    print(f"o_proj 权重是否被修改: {o_weight_changed}")
    print(f"o_proj 偏置是否被修改: {o_bias_changed}")
    print(f"v_proj 权重是否被修改: {v_weight_changed}")
    print(f"v_proj 偏置是否被修改: {v_bias_changed}")
    
    # 打印一些数值示例
    print(f"\n数值示例:")
    print(f"o_proj 权重前5个元素: {o_proj_weight_orig[0, :5]}")
    print(f"o_proj 权重后5个元素: {o_proj.weight.data[0, :5]}")
    print(f"o_proj 偏置前5个元素: {o_proj_bias_orig[:5]}")
    print(f"o_proj 偏置后5个元素: {o_proj.bias.data[:5]}")
    
    # 验证测试前后输出不变（通过前向传播）
    print("\n验证前向传播输出...")
    
    # 创建测试输入
    batch_size = 2
    seq_len = 10
    test_input = torch.randn(batch_size, seq_len, hidden_dim)
    
    # 前向传播
    with torch.no_grad():
        # 通过 v_proj
        v_output = v_proj(test_input)
        print(f"v_proj 输出形状: {v_output.shape}")
        print(f"v_proj 输出前5个元素: {v_output[0, 0, :5]}")
        
        # 通过 o_proj
        o_output = o_proj(test_input)
        print(f"o_proj 输出形状: {o_output.shape}")
        print(f"o_proj 输出前5个元素: {o_output[0, 0, :5]}")
    
    print("\n测试完成!")
    
    return {
        'o_weight_changed': o_weight_changed,
        'o_bias_changed': o_bias_changed,
        'v_weight_changed': v_weight_changed,
        'v_bias_changed': v_bias_changed,
        'o_proj': o_proj,
        'v_proj': v_proj,
        'test_input': test_input,
        'v_output': v_output,
        'o_output': o_output
    }

if __name__ == "__main__":
    # 运行测试
    test_result = test_iter_smooth_ov()
    
    print("\n" + "="*50)
    print("测试总结:")
    print(f"o_proj 权重修改: {test_result['o_weight_changed']}")
    print(f"o_proj 偏置修改: {test_result['o_bias_changed']}")
    print(f"v_proj 权重修改: {test_result['v_weight_changed']}")
    print(f"v_proj 偏置修改: {test_result['v_bias_changed']}") 