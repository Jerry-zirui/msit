# SSZ量化算法使用指南

## 概述

SSZ (Scan-Scale-Zero) 是一种权重量化算法，通过迭代搜索最优的缩放因子（scale）和偏移量（offset）来最小化量化误差。

## 算法原理

SSZ算法基于以下核心思想：

1. **迭代优化**：通过多次迭代来逐步优化量化参数
2. **最小二乘法**：使用最小二乘法计算当前最优的 scale 和 offset
3. **贪心更新**：只保留能改善量化误差的参数
4. **收敛判断**：通过相对和绝对误差变化来判断收敛

### 算法流程

```
1. 使用 minmax 观察器初始量化参数 scale 和 offset
2. 通过最小二乘法计算当前最优的 scale 和 offset
3. 比较新旧参数的量化误差，保留更好的参数
4. 重复步骤 2-3 直到收敛或达到最大迭代次数，得到最终的量化参数
```

## 使用方法

### 1. 基本配置

通过 `QConfig` 的 `method` 属性启用 SSZ 量化：

```python
from msmodelslim.quant.quantizer.base import QConfig
from msmodelslim.quant.quantizer.impl.ssz import WeightPerChannelSsz

# 创建SSZ量化配置
config = QConfig(
    dtype="int8",           # 量化数据类型
    scope="per_channel",    # 量化范围：per_channel
    method="ssz",          # 量化方法：ssz
    symmetric=True         # 对称量化
)
```

### 2. 创建量化器

```python
# 方法1：直接创建
quantizer = WeightPerChannelSsz(config)

# 方法2：通过工厂方法创建
from msmodelslim.quant.quantizer.base import AutoWeightQuantizer
quantizer = AutoWeightQuantizer.from_config(config)
```

### 3. 初始化权重

```python
import torch
from msmodelslim.core.QAL.qbase import QStorage, QDType

# 创建权重张量
weight_tensor = torch.randn(512, 1024)  # 2D张量
weight_storage = QStorage(QDType.FLOAT, weight_tensor)

# 初始化量化器
quantizer.init_weight(weight_storage, bias=None)
```

### 4. 执行量化

```python
# 执行量化（第一次调用时会进行量化计算）
dequantized_weight = quantizer.forward()

# 获取量化后的权重存储
q_storage = quantizer.get_q_storage()

# 获取量化参数
q_param = quantizer.get_q_param()
```

## 配置参数详解

### QConfig参数

| 参数 | 类型 | 说明 | 可选值 |
|------|------|------|--------|
| `dtype` | str | 量化数据类型 | "int8", "int4" 等 |
| `scope` | str | 量化范围 | "per_channel", "per_tensor" |
| `method` | str | 量化方法 | "ssz" |
| `symmetric` | bool | 是否对称量化 | True/False |
| `ext` | dict | 扩展参数 | 自定义字典 |

### 算法参数

SSZ算法内部使用以下参数（可通过修改源码调整）：

```python
SCALE_SEARCH_ITER_NUM = 20                    # 最大迭代次数
SCALE_SEARCH_CONVERGE_THRESHOLD = 1e-10       # 收敛阈值
SCALE_SEARCH_MIN_SCALE = 1e-5                 # 最小缩放因子
```

## 完整示例

### 示例1：对称量化

```python
import torch
from msmodelslim.quant.quantizer.base import QConfig
from msmodelslim.quant.quantizer.base import AutoWeightQuantizer
from msmodelslim.core.QAL.qbase import QStorage, QDType

# 1. 创建配置
config = QConfig(
    dtype="int8",
    scope="per_channel", 
    method="ssz",
    symmetric=True
)

# 2. 创建量化器
quantizer = AutoWeightQuantizer.from_config(config)

# 3. 准备权重数据
weight_tensor = torch.randn(256, 512)
weight_storage = QStorage(QDType.FLOAT, weight_tensor)

# 4. 初始化权重
quantizer.init_weight(weight_storage)

# 5. 执行量化
dequantized_weight = quantizer.forward()

# 6. 获取量化结果
q_storage = quantizer.get_q_storage()
q_param = quantizer.get_q_param()

print(f"原始权重形状: {weight_tensor.shape}")
print(f"量化后权重形状: {q_storage.value.shape}")
print(f"量化参数: {q_param}")
```

## 性能特点

### 优势

1. **高精度**：通过迭代优化减少量化误差
2. **自适应**：自动调整量化参数以适应不同权重分布
3. **稳定性**：使用收敛判断确保算法稳定性

### 适用场景

- 对精度要求较高的模型量化
- 权重分布不均匀的神经网络层

### 注意事项

1. **计算开销**：SSZ算法需要多次迭代，计算开销较大
2. **初始化依赖**：需要先使用MinMax观察器计算初始量化范围
3. **使用限制**：目前开放了 int8 场景的 per_channel 对称量化，int4 场景的 per_channel 非对称量化和其他量化粒度 per_tensor 和 per_group 量化暂不支持，后续会逐步支持，请关注后续版本更新。


## 总结

SSZ量化算法通过迭代优化量化参数，能够显著提高量化模型的精度。通过合理配置 `QConfig` 参数，可以轻松集成到现有的量化流程中。该算法特别适用于对精度要求较高的场景，是神经网络量化的重要工具。 

TestWeightPerChannelSsz	初始化测试	创建QConfig配置对象	实例化WeightPerChannelSsz量化器	1. quantizer.config == self.config<br>2. quantizer.minmax_observer是MsMinMaxObserver实例<br>3. quantizer.weight == None<br>4. quantizer.bias == None<br>5. quantizer.w_q_param == None<br>6. quantizer.w_q_storage == None<br>7. quantizer.is_quantized == False
TestWeightPerChannelSsz	权重初始化验证	创建量化器实例	使用无效权重类型（torch.Tensor）调用init_weight	抛出ValidationError异常，错误信息包含"instance of QStorage"
TestWeightPerChannelSsz	权重初始化验证	创建量化器实例和有效权重	使用无效bias类型（字符串）调用init_weight	抛出ValidationError异常，错误信息包含"instance of Tensor"
TestWeightPerChannelSsz	forward前获取q_storage	创建量化器实例	调用get_q_storage()	抛出SpecError异常，错误信息为"No q_storage was set"
TestWeightPerChannelSsz	forward前获取q_param	创建量化器实例	调用get_q_param()	抛出SpecError异常，错误信息为"No q_param was set"
TestWeightPerChannelSsz	forward后获取q_storage和q_param	创建量化器实例，初始化权重和偏置，执行forward	调用get_q_storage()和get_q_param()	1. q_storage不为None<br>2. q_param不为None
TestWeightPerChannelSsz	未初始化权重时forward	创建量化器实例	直接调用forward()	抛出SpecError异常，错误信息为"No weight was set"
TestWeightPerChannelSsz	正常权重初始化和forward	创建量化器实例	初始化权重和偏置，执行forward	1. quantizer.weight == weight<br>2. quantizer.bias == bias<br>3. q_param不为None<br>4. q_param.scheme == self.config.to_scheme()<br>5. q_param.ext包含"scale"和"offset"键<br>6. scale和offset都是torch.Tensor类型<br>7. scale.shape == (weight.value.shape[0],)<br>8. offset.shape == (weight.value.shape[0],)<br>9. q_storage不为None<br>10. result.shape == weight.value.shape
TestWeightPerChannelSsz	一维权重forward	创建量化器实例，初始化一维权重	执行forward()	抛出SpecError异常，错误信息为"Weight must be a 2D tensor"
TestWeightPerChannelSsz	三维权重forward	创建量化器实例，初始化三维权重	执行forward()	抛出SpecError异常，错误信息为"Weight must be a 2D tensor"
TestWeightPerChannelSsz	不同权重形状处理	创建量化器实例	使用不同形状的权重(10,20)、(32,64)、(128,256)进行测试	对于每个形状：<br>1. result.shape == weight.value.shape<br>2. q_param不为None<br>3. q_param.scheme == self.config.to_scheme()<br>4. q_param.ext["scale"].shape == (shape[0],)<br>5. q_param.ext["offset"].shape == (shape[0],)
TestWeightPerChannelSsz	自动量化器创建	准备QConfig配置	通过AutoWeightQuantizer.from_config创建	返回的quantizer是WeightPerChannelSsz的实例
TestSszCalculateQparam	对称量化测试	创建测试权重和初始量化参数	调用ssz_calculate_qparam函数	1. result_q_param不为None<br>2. result_q_param.scheme == self.symmetric_config.to_scheme()<br>3. result_q_param.ext包含"scale"和"offset"键<br>4. scale和offset都是torch.Tensor类型<br>5. scale.shape == (weight.value.shape[0],)<br>6. offset.shape == (weight.value.shape[0],)<br>7. offset.max() == 0 且 offset.min() == 0
TestSszCalculateQparam	非对称量化测试	创建测试权重和初始量化参数	调用ssz_calculate_qparam函数	1. result_q_param不为None<br>2. result_q_param.scheme == self.asymmetric_config.to_scheme()<br>3. result_q_param.ext包含"scale"和"offset"键<br>4. scale和offset都是torch.Tensor类型<br>5. scale.shape == (weight.value.shape[0],)<br>6. offset.shape == (weight.value.shape[0],)<br>7. offset.max() != 0 或 offset.min() != 0
TestSszCalculateQparam	scale和offset有效性验证	创建测试权重和初始量化参数	调用ssz_calculate_qparam函数	1. scale的所有元素都是有限值（torch.all(torch.isfinite(scale))）<br>2. scale的所有元素都不为零（torch.all(scale != 0)）<br>3. offset的所有元素都是有限值（torch.all(torch.isfinite(offset))）