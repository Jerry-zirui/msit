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

"""
FloatSparseProcessor 配置示例

这个文件展示了如何使用 FloatSparseProcessor 来配置浮点稀疏处理。
"""

from msmodelslim.quant.processor.sparse.float_sparse import (
    FloatSparseProcessorConfig, 
    FloatSparseConfig, 
    ClipConfig
)

# 基础配置示例
basic_config = FloatSparseProcessorConfig(
    type="float_sparse",
    float_sparse_config=FloatSparseConfig(
        sparse_ratio=0.5,  # 50%的稀疏率
        clip_config=ClipConfig(
            is_clip=True,
            keep_proportion=0.02,  # 保留2%的权重
            keep_bits=8  # 8位量化
        )
    ),
    include=["model.layers.*"],  # 包含所有transformer层
    exclude=["model.layers.0"]   # 排除第一层
)

# 高级配置示例（使用ADMM参数）
advanced_config = FloatSparseProcessorConfig(
    type="float_sparse",
    float_sparse_config=FloatSparseConfig(
        sparse_ratio=0.7,  # 70%的稀疏率
        clip_config=ClipConfig(
            is_clip=True,
            keep_proportion=0.05,  # 保留5%的权重
            keep_bits=6  # 6位量化
        ),
        # ADMM特定参数
        prune_n=0,           # 不使用结构化稀疏
        prune_m=0,           # 不使用结构化稀疏
        percdamp=0.1,        # ADMM阻尼参数
        iterative_prune=20,  # 20次迭代剪枝
        iters=30,            # 30次ADMM迭代
        per_out=False        # 不使用按输出维度剪枝
    ),
    include=["model.layers.*.self_attn", "model.layers.*.mlp"],  # 只处理注意力层和MLP层
    exclude=[]
)

# 结构化稀疏配置示例
structured_config = FloatSparseProcessorConfig(
    type="float_sparse",
    float_sparse_config=FloatSparseConfig(
        sparse_ratio=0.6,  # 60%的稀疏率
        clip_config=ClipConfig(
            is_clip=True,
            keep_proportion=0.03,  # 保留3%的权重
            keep_bits=7  # 7位量化
        ),
        # 结构化稀疏参数
        prune_n=4,          # 4:4结构化稀疏
        prune_m=4,          # 4:4结构化稀疏
        percdamp=0.15,      # 较高的阻尼参数
        iterative_prune=15,  # 15次迭代剪枝
        iters=25,            # 25次ADMM迭代
        per_out=False        # 不使用按输出维度剪枝
    ),
    include=["model.layers.*"],  # 包含所有层
    exclude=[]
)

# 轻量级配置示例（快速稀疏）
lightweight_config = FloatSparseProcessorConfig(
    type="float_sparse",
    float_sparse_config=FloatSparseConfig(
        sparse_ratio=0.3,  # 30%的稀疏率
        clip_config=ClipConfig(
            is_clip=False,  # 不进行量化clip
            keep_proportion=0.01,  # 保留1%的权重
            keep_bits=8  # 8位量化
        ),
        # 快速稀疏参数
        prune_n=0,           # 不使用结构化稀疏
        prune_m=0,           # 不使用结构化稀疏
        percdamp=0.05,       # 较低的阻尼参数
        iterative_prune=5,   # 只进行5次迭代剪枝
        iters=10,            # 只进行10次ADMM迭代
        per_out=False        # 不使用按输出维度剪枝
    ),
    include=["model.layers.*"],  # 包含所有层
    exclude=[]
)

def get_config_by_name(config_name: str) -> FloatSparseProcessorConfig:
    """
    根据配置名称获取配置
    
    Args:
        config_name: 配置名称 ("basic", "advanced", "structured", "lightweight")
        
    Returns:
        FloatSparseProcessorConfig: 对应的配置对象
        
    Raises:
        ValueError: 当配置名称不存在时
    """
    configs = {
        "basic": basic_config,
        "advanced": advanced_config,
        "structured": structured_config,
        "lightweight": lightweight_config
    }
    
    if config_name not in configs:
        raise ValueError(f"未知的配置名称: {config_name}. 可用配置: {list(configs.keys())}")
    
    return configs[config_name]

# 使用示例
if __name__ == "__main__":
    # 获取基础配置
    config = get_config_by_name("basic")
    print(f"稀疏率: {config.float_sparse_config.sparse_ratio}")
    print(f"保留比例: {config.float_sparse_config.clip_config.keep_proportion}")
    print(f"量化位数: {config.float_sparse_config.clip_config.keep_bits}")
    print(f"包含模块: {config.include}")
    print(f"排除模块: {config.exclude}")
