# FloatSparseProcessor 使用指南

## 概述

`FloatSparseProcessor` 是一个基于ADMM算法的浮点稀疏处理器，专门用于在layer-wise量化框架中进行模型稀疏化。它结合了ADMM（Alternating Direction Method of Multipliers）优化算法和量化技术，能够有效地减少模型参数数量同时保持模型性能。

## 主要特性

- **ADMM稀疏算法**: 使用先进的ADMM优化算法进行权重稀疏化
- **Layer-wise处理**: 支持逐层处理，与现有框架完美集成
- **灵活配置**: 支持多种稀疏策略和量化参数配置
- **资源管理**: 自动管理内存和计算资源，避免内存泄漏
- **Hook机制**: 使用PyTorch hook机制收集激活统计信息

## 架构设计

### 处理流程

1. **预处理阶段 (preprocess)**: 安装前向hook，为所有符合条件的Linear模块创建ADMM稀疏器
2. **处理阶段 (process)**: 验证模块状态和hook状态，确保数据收集准备就绪
3. **后处理阶段 (postprocess)**: 应用ADMM稀疏算法，执行量化clip，更新输出数据

### 核心组件

- **AdmmPruner**: ADMM稀疏算法的核心实现
- **Hook系统**: 自动收集激活统计信息
- **配置管理**: 灵活的稀疏和量化参数配置
- **资源清理**: 自动管理内存和计算资源

## 配置参数

### FloatSparseConfig

```python
class FloatSparseConfig(BaseModel):
    sparse_ratio: float = 0.4          # 稀疏比例
    clip_config: ClipConfig            # 量化clip配置
    
    # ADMM特定参数
    prune_n: int = 0                   # 结构化稀疏参数n
    prune_m: int = 0                   # 结构化稀疏参数m
    percdamp: float = 0.1              # ADMM阻尼参数
    iterative_prune: int = 15          # 迭代剪枝次数
    iters: int = 20                    # ADMM迭代次数
    per_out: bool = False              # 是否按输出维度剪枝
```

### ClipConfig

```python
class ClipConfig(BaseModel):
    is_clip: bool = True               # 是否进行量化clip
    keep_proportion: float = 0.02      # 保留比例
    keep_bits: int = 8                 # 保留位数
```

## 使用方法

### 1. 基础配置

```python
from msmodelslim.quant.processor.sparse.float_sparse import (
    FloatSparseProcessorConfig, 
    FloatSparseConfig, 
    ClipConfig
)

config = FloatSparseProcessorConfig(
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
```

### 2. 高级配置（使用ADMM参数）

```python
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
```

### 3. 结构化稀疏配置

```python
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
```

## 集成到框架

### 1. 在配置文件中添加

```python
# 在你的量化配置中添加
processor_configs = {
    "float_sparse": config  # 使用上面定义的配置
}
```

### 2. 框架自动调度

框架会自动按照以下顺序调用处理器方法：

1. `preprocess()`: 安装hook，准备数据收集
2. `process()`: 验证模块状态，准备前向传播
3. `postprocess()`: 应用稀疏算法，更新输出

## 性能优化建议

### 1. 稀疏率选择

- **轻量级模型**: 使用30-50%的稀疏率
- **中等模型**: 使用50-70%的稀疏率
- **大型模型**: 使用70-90%的稀疏率

### 2. ADMM参数调优

- **percdamp**: 0.05-0.2，值越大收敛越慢但越稳定
- **iterative_prune**: 5-30，值越大剪枝效果越好但计算时间越长
- **iters**: 10-50，值越大ADMM收敛越好但计算时间越长

### 3. 模块选择策略

- **注意力层**: 通常可以承受更高的稀疏率
- **MLP层**: 需要更保守的稀疏率
- **嵌入层**: 通常保持完整，不进行稀疏化

## 注意事项

1. **内存管理**: 处理器会自动管理内存，但建议在大型模型上监控内存使用
2. **计算时间**: ADMM算法可能需要较长的计算时间，特别是在高稀疏率下
3. **模型兼容性**: 确保模型支持权重修改，某些冻结的模型可能无法正常工作
4. **精度平衡**: 在稀疏率和模型精度之间找到合适的平衡点

## 故障排除

### 常见问题

1. **Hook安装失败**: 检查模块是否为nn.Linear类型
2. **内存不足**: 减少batch size或降低稀疏率
3. **收敛缓慢**: 调整percdamp参数或减少iterative_prune次数
4. **精度下降**: 降低稀疏率或增加keep_proportion

### 调试技巧

1. 启用详细日志记录
2. 监控内存使用情况
3. 检查稀疏后的权重分布
4. 验证前向传播结果

## 扩展开发

### 自定义稀疏策略

你可以通过继承`FloatSparseProcessor`来实现自定义的稀疏策略：

```python
class CustomSparseProcessor(FloatSparseProcessor):
    def _apply_sparse(self, prefix: str, module: nn.Module) -> None:
        # 实现你的自定义稀疏逻辑
        pass
```

### 集成新的量化方法

可以通过修改`_apply_clip`方法来集成新的量化技术：

```python
def _apply_clip(self, prefix: str, module: nn.Module) -> None:
    # 实现你的自定义量化逻辑
    pass
```

## 总结

`FloatSparseProcessor`提供了一个强大而灵活的浮点稀疏解决方案，能够有效地减少模型参数数量同时保持模型性能。通过合理的参数配置和策略选择，你可以在模型压缩和性能之间找到最佳的平衡点。
