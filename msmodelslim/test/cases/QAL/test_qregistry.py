#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import torch

from msmodelslim.core.QAL import QDType, QParam, QTensor
from msmodelslim.core.QAL.qregistry import QFuncRegistry


# 定义具体的量化类型和参数
class Int8DType(QDType):
    def __init__(self):
        self.name = "int8"
        self.bit_width = 8


class Int16DType(QDType):
    def __init__(self):
        self.name = "int16"
        self.bit_width = 16


class SymmetricQParam(QParam):
    def __init__(self, scale: float):
        self.symmetric = True
        self.scale = scale


class AsymmetricQParam(QParam):
    def __init__(self, scale: float, zero_point: int):
        self.symmetric = False
        self.scale = scale
        self.zero_point = zero_point


# 定义具体的量化张量实现
class Int8QTensor(QTensor):
    def __init__(self, data: torch.Tensor, q_param: QParam, q_dtype: QDType):
        self.data = data
        self.q_param = q_param
        self.q_dtype = q_dtype
        self.src_shape = data.shape
        self.src_dtype = data.dtype

    def dequantize(self) -> torch.Tensor:
        if isinstance(self.q_param, SymmetricQParam):
            return self.data.float() * self.q_param.scale
        else:
            return (self.data.float() - self.q_param.zero_point) * self.q_param.scale


# 使用已注册的API，而不是重新注册
from msmodelslim.core.QAL.qapi import quantize


# 实现具体的量化函数
@QFuncRegistry.register(dispatch_key=(Int8DType, SymmetricQParam), api_name="quantize")
def quantize_int8_symmetric(tensor: torch.Tensor, q_param: SymmetricQParam, q_dtype: Int8DType) -> Int8QTensor:
    # 简单的对称量化实现
    quantized_data = torch.round(tensor / q_param.scale).clamp(-128, 127).to(torch.int8)
    return Int8QTensor(quantized_data, q_param, q_dtype)


@QFuncRegistry.register(dispatch_key=(Int8DType, AsymmetricQParam), api_name="quantize")
def quantize_int8_asymmetric(tensor: torch.Tensor, q_param: AsymmetricQParam, q_dtype: Int8DType) -> Int8QTensor:
    # 简单的非对称量化实现
    quantized_data = torch.round(tensor / q_param.scale + q_param.zero_point).clamp(0, 255).to(torch.uint8)
    return Int8QTensor(quantized_data, q_param, q_dtype)


def test_qregistry():
    """测试QFuncRegistry的功能"""
    print("开始测试QFuncRegistry...")

    # 创建测试数据
    tensor = torch.randn(3, 3) * 10
    print(f"原始张量:\n{tensor}")

    # 测试对称量化
    symmetric_param = SymmetricQParam(0.1)
    int8_dtype = Int8DType()

    print(f"\n使用对称量化参数: scale={symmetric_param.scale}")
    q_tensor_sym = quantize(tensor, symmetric_param, int8_dtype)
    print(f"量化后张量:\n{q_tensor_sym.data}")

    dequantized_sym = q_tensor_sym.dequantize()
    print(f"反量化后张量:\n{dequantized_sym}")

    # 测试非对称量化
    asymmetric_param = AsymmetricQParam(0.1, 128)

    print(f"\n使用非对称量化参数: scale={asymmetric_param.scale}, zero_point={asymmetric_param.zero_point}")
    q_tensor_asym = quantize(tensor, asymmetric_param, int8_dtype)
    print(f"量化后张量:\n{q_tensor_asym.data}")

    dequantized_asym = q_tensor_asym.dequantize()
    print(f"反量化后张量:\n{dequantized_asym}")

    print("\n测试完成!")


if __name__ == "__main__":
    test_qregistry()
