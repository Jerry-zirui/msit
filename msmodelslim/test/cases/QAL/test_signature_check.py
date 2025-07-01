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

from typing import Tuple, Type

import torch

from msmodelslim.core.QAL import QDType, QParam, QTensor
from msmodelslim.core.QAL.qregistry import QFuncRegistry


# 定义具体的量化类型和参数
class Int8DType(QDType):
    def __init__(self):
        self.name = "int8"
        self.bit_width = 8


class SymmetricQParam(QParam):
    def __init__(self, scale: float):
        self.symmetric = True
        self.scale = scale


# 定义具体的量化张量实现
class Int8QTensor(QTensor):
    def __init__(self, data: torch.Tensor, q_param: QParam, q_dtype: QDType):
        self.data = data
        self.q_param = q_param
        self.q_dtype = q_dtype
        self.src_shape = data.shape
        self.src_dtype = data.dtype

    def dequantize(self) -> torch.Tensor:
        return self.data.float() * self.q_param.scale


# 声明API
@QFuncRegistry.register_api(dispatch_key=Tuple[Type[QDType], Type[QParam]])
def quantize_test(tensor: torch.Tensor, q_param: QParam, q_dtype: QDType) -> QTensor:
    return QFuncRegistry.dispatch("quantize_test", (type(q_dtype), type(q_param)), tensor, q_param, q_dtype)


def test_signature_compatibility():
    """测试签名兼容性检查"""
    print("开始测试签名兼容性检查...")

    # 测试1: 正确的签名
    try:
        @QFuncRegistry.register(dispatch_key=(Int8DType, SymmetricQParam), api_name="quantize_test")
        def quantize_correct(tensor: torch.Tensor, q_param: QParam, q_dtype: QDType) -> Int8QTensor:
            assert isinstance(q_param, SymmetricQParam)
            quantized_data = torch.round(tensor / q_param.scale).clamp(-128, 127).to(torch.int8)
            return Int8QTensor(quantized_data, q_param, q_dtype)

        print("✓ 正确签名的函数注册成功")
    except Exception as e:
        print(f"✗ 正确签名的函数注册失败: {e}")

    # 测试2: 错误的签名 - 参数数量不匹配
    try:
        @QFuncRegistry.register(dispatch_key=(Int8DType, SymmetricQParam), api_name="quantize_test")
        def quantize_wrong_params(tensor: torch.Tensor, q_param: QParam) -> Int8QTensor:
            # 缺少 q_dtype 参数
            return Int8QTensor(torch.zeros(1), q_param, Int8DType())

        print("✗ 错误签名的函数应该注册失败，但成功了")
    except ValueError as e:
        print(f"✓ 正确捕获签名不匹配错误: {e}")
    except Exception as e:
        print(f"✗ 捕获了意外的错误: {e}")

    # 测试3: 错误的签名 - 参数顺序不匹配
    try:
        @QFuncRegistry.register(dispatch_key=(Int8DType, SymmetricQParam), api_name="quantize_test")
        def quantize_wrong_order(q_param: QParam, tensor: torch.Tensor, q_dtype: QDType) -> Int8QTensor:
            # 参数顺序错误
            return Int8QTensor(torch.zeros(1), q_param, q_dtype)

        print("✗ 错误参数顺序的函数应该注册失败，但成功了")
    except ValueError as e:
        print(f"✓ 正确捕获签名不匹配错误: {e}")
    except Exception as e:
        print(f"✗ 捕获了意外的错误: {e}")

    print("\n测试完成!")


if __name__ == "__main__":
    test_signature_compatibility()
