# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import torch.nn as nn
import torch.nn.functional as F


class FakeLinearQuantizerOfW8A16OrW4A16(nn.Module):
    def __init__(self):
        super().__init__()
        self.deq_weight = None
        self.quant_bias = None
        self.device = None
        self.dtype = None

    # 传入linear、quant_weight、weight_offset、weight_scale参数的字典
    def set_param(self, linear: nn.Module = None, **quant_params):
        self.device = linear.weight.device
        self.dtype = linear.weight.dtype
        quant_weight = quant_params.get('quant_weight', None)
        if quant_weight is not None:
            quant_weight = quant_weight.to(self.device)
        weight_offset = quant_params.get('weight_offset', None)
        if weight_offset is not None:
            weight_offset = weight_offset.to(self.device)
        weight_scale = quant_params.get('weight_scale', None)
        if weight_scale is not None:
            weight_scale = weight_scale.to(self.device)
        ori_weight_shape = quant_weight.shape
        if len(ori_weight_shape) != 2:
            raise ValueError("original weight scale is not valid.")
        if len(weight_scale.shape) != 2:
            raise ValueError("Weight scale shape is not valid.")

        # 如果weight_scale形状为(4096,1),直接广播计算
        if weight_scale.shape[1] == 1:
            if weight_scale.shape[0] == ori_weight_shape[0]:
                deq_weight = (quant_weight - weight_offset) * weight_scale
            else:
                # 计算group_size用于后续处理
                channel_num = ori_weight_shape[1]
                total_groups = weight_scale.shape[0]
                if total_groups == 0 or ori_weight_shape[0] == 0:
                    raise ZeroDivisionError("Invalid dimensions for computing group_size")
                # 确保能够整除
                if (ori_weight_shape[0] * channel_num) % total_groups != 0:
                    raise ValueError("Weight dimensions not compatible with group size")
                group_size = (ori_weight_shape[0] * channel_num) // total_groups
                
                quant_weight = quant_weight.reshape(-1, group_size)
                deq_weight = (quant_weight - weight_offset) * weight_scale
                deq_weight = deq_weight.reshape(ori_weight_shape)
        # 如果weight_scale形状为(4096,4096/group_size),需要调整scale形状以匹配权重
        else:
            channel_num = ori_weight_shape[1]
            if weight_scale.shape[1] == 0:
                raise ZeroDivisionError("Weight scale shape[1] is 0")
            group_size = channel_num // weight_scale.shape[1]
            if channel_num % weight_scale.shape[1] != 0:
                raise ValueError("Channel number not divisible by weight scale width")
            
            weight_scale = weight_scale.unsqueeze(-1).expand(-1, -1, group_size).reshape(ori_weight_shape)
            weight_offset = weight_offset.unsqueeze(-1).expand(-1, -1, group_size).reshape(ori_weight_shape)
            deq_weight = (quant_weight - weight_offset) * weight_scale
        self.deq_weight = deq_weight.to(self.dtype)
        try:
            self.quant_bias = linear.bias.data.to(self.device)
        except AttributeError:
            self.quant_bias = None

    def forward(self, x):
        return F.linear(x, self.deq_weight, self.quant_bias)
