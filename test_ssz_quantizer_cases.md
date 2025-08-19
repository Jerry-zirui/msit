 # SSZ量化器测试用例文档

## 概述
本文档详细描述了SSZ量化器的测试用例，包括测试类、用例名称、前置操作、操作方式和预期结果。

## 测试用例表格

| 测试类 | 用例名称 | 前置操作 | 操作方式 | 预期结果 |
|--------|----------|----------|----------|----------|
| **TestWeightPerChannelSsz** | 初始化测试 | 创建QConfig配置对象 | 实例化WeightPerChannelSsz量化器 | 1. `quantizer.config == self.config`<br>2. `quantizer.minmax_observer`是MsMinMaxObserver实例<br>3. `quantizer.weight == None`<br>4. `quantizer.bias == None`<br>5. `quantizer.w_q_param == None`<br>6. `quantizer.w_q_storage == None`<br>7. `quantizer.is_quantized == False` |
| **TestWeightPerChannelSsz** | 权重初始化验证 | 创建量化器实例 | 使用无效权重类型（torch.Tensor）调用`init_weight` | 抛出`ValidationError`异常，错误信息包含"instance of QStorage" |
| **TestWeightPerChannelSsz** | 权重初始化验证 | 创建量化器实例和有效权重 | 使用无效bias类型（字符串）调用`init_weight` | 抛出`ValidationError`异常，错误信息包含"instance of Tensor" |
| **TestWeightPerChannelSsz** | forward前获取q_storage | 创建量化器实例 | 调用`get_q_storage()` | 抛出`SpecError`异常，错误信息为"No q_storage was set" |
| **TestWeightPerChannelSsz** | forward前获取q_param | 创建量化器实例 | 调用`get_q_param()` | 抛出`SpecError`异常，错误信息为"No q_param was set" |
| **TestWeightPerChannelSsz** | forward后获取q_storage和q_param | 创建量化器实例，初始化权重和偏置，执行forward | 调用`get_q_storage()`和`get_q_param()` | 1. `q_storage`不为None<br>2. `q_param`不为None |
| **TestWeightPerChannelSsz** | 未初始化权重时forward | 创建量化器实例 | 直接调用`forward()` | 抛出`SpecError`异常，错误信息为"No weight was set" |
| **TestWeightPerChannelSsz** | 正常权重初始化和forward | 创建量化器实例 | 初始化权重和偏置，执行forward | 1. `quantizer.weight == weight`<br>2. `quantizer.bias == bias`<br>3. `q_param`不为None<br>4. `q_param.scheme == self.config.to_scheme()`<br>5. `q_param.ext`包含"scale"和"offset"键<br>6. scale和offset都是torch.Tensor类型<br>7. `scale.shape == (weight.value.shape[0],)`<br>8. `offset.shape == (weight.value.shape[0],)`<br>9. `q_storage`不为None<br>10. `result.shape == weight.value.shape` |
| **TestWeightPerChannelSsz** | 一维权重forward | 创建量化器实例，初始化一维权重 | 执行`forward()` | 抛出`SpecError`异常，错误信息为"Weight must be a 2D tensor" |
| **TestWeightPerChannelSsz** | 三维权重forward | 创建量化器实例，初始化三维权重 | 执行`forward()` | 抛出`SpecError`异常，错误信息为"Weight must be a 2D tensor" |
| **TestWeightPerChannelSsz** | 不同权重形状处理 | 创建量化器实例 | 使用不同形状的权重(10,20)、(32,64)、(128,256)进行测试 | 对于每个形状：<br>1. `result.shape == weight.value.shape`<br>2. `q_param`不为None<br>3. `q_param.scheme == self.config.to_scheme()`<br>4. `q_param.ext["scale"].shape == (shape[0],)`<br>5. `q_param.ext["offset"].shape == (shape[0],)` |
| **TestWeightPerChannelSsz** | 自动量化器创建 | 准备QConfig配置 | 通过`AutoWeightQuantizer.from_config`创建 | 返回的quantizer是`WeightPerChannelSsz`的实例 |
| **TestSszCalculateQparam** | 对称量化测试 | 创建测试权重和初始量化参数 | 调用`ssz_calculate_qparam`函数 | 1. `result_q_param`不为None<br>2. `result_q_param.scheme == self.symmetric_config.to_scheme()`<br>3. `result_q_param.ext`包含"scale"和"offset"键<br>4. scale和offset都是torch.Tensor类型<br>5. `scale.shape == (weight.value.shape[0],)`<br>6. `offset.shape == (weight.value.shape[0],)`<br>7. `offset.max() == 0` 且 `offset.min() == 0` |
| **TestSszCalculateQparam** | 非对称量化测试 | 创建测试权重和初始量化参数 | 调用`ssz_calculate_qparam`函数 | 1. `result_q_param`不为None<br>2. `result_q_param.scheme == self.asymmetric_config.to_scheme()`<br>3. `result_q_param.ext`包含"scale"和"offset"键<br>4. scale和offset都是torch.Tensor类型<br>5. `scale.shape == (weight.value.shape[0],)`<br>6. `offset.shape == (weight.value.shape[0],)`<br>7. `offset.max() != 0` 或 `offset.min() != 0` |
| **TestSszCalculateQparam** | scale和offset有效性验证 | 创建测试权重和初始量化参数 | 调用`ssz_calculate_qparam`函数 | 1. scale的所有元素都是有限值（`torch.all(torch.isfinite(scale))`）<br>2. scale的所有元素都不为零（`torch.all(scale != 0)`）<br>3. offset的所有元素都是有限值（`torch.all(torch.isfinite(offset))`） |

## 测试覆盖范围总结

### 1. 初始化测试
- 验证量化器的正确初始化
- 检查所有属性的默认值设置

### 2. 输入验证测试
- 验证无效输入的处理
- 确保类型检查机制正常工作

### 3. 状态管理测试
- 验证在不同状态下获取q_storage和q_param的行为
- 确保状态转换的正确性

### 4. 权重形状验证
- 验证对不同维度权重的处理
- 确保只接受2D张量作为权重

### 5. 量化参数计算测试
- 验证对称和非对称量化的参数计算
- 确保scale和offset的正确性

### 6. 数值有效性测试
- 验证计算结果的数值有效性
- 确保没有NaN或无穷大值

### 7. 工厂模式测试
- 验证通过自动量化器创建实例
- 确保工厂模式的正确实现

## 测试配置说明

### QConfig配置
```python
QConfig(
    dtype="int8",
    scope="per_channel", 
    method="ssz",
    symmetric=True
)
```

### 测试权重形状
- 有效形状：(10, 20), (32, 64), (128, 256)
- 无效形状：(10,), (10, 20, 30)

### 量化类型
- 对称量化：offset全为0
- 非对称量化：offset不全为0

## 异常处理

测试用例覆盖了以下异常情况：
- `ValidationError`：输入类型验证失败
- `SpecError`：状态错误或配置错误

## 注意事项

1. 所有测试都使用pytest框架
2. 测试数据使用随机生成的张量
3. 量化参数的计算依赖于minmax observer
4. Per-channel量化确保每个输出通道有独立的scale和offset