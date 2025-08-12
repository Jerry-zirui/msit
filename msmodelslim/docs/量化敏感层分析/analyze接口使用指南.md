# 量化敏感层分析工具使用指南

## 概述

`analyze` 是 msModelSlim 工具中的量化敏感层分析功能接口，用于分析模型中各层的量化敏感度，帮助用户识别哪些层在量化过程中最容易受到影响，从而进行针对性的优化。

## 功能特性

- **多维度分析**: 支持std、quantile、kurtosis三种衡量算法，从数据分布、稳健性和峰态特征等多角度精准评估层敏感度。
- **灵活配置**: 支持自定义校准数据集（JSON/JSONL格式）、层名匹配，以及丰富的参数选项，满足不同量化场景需求
- **智能输出**: 支持打印最敏感的TopK层列表，实际打印数量可能略大于或等于目标数量，如QKV一起回退。

## 命令格式

```bash
msmodelslim analyze [参数选项]
```

## 参数说明

### 必需参数

#### `--model_type`
- **类型**: `str`
- **必需**: 是
- **描述**: 模型类型，用于指定要分析的模型架构。
- **示例值**:
  - `Qwen2.5-7B-Instruct`
  - `Qwen-QwQ-32B`
  - `Llama-2-7B`
  - `GLM-4-9B`
- **限制**: 必须是支持的模型类型。

#### `--model_path`
- **类型**: `str` (路径)
- **必需**: 是
- **描述**: 原始模型的路径。
- **限制**:
  - 路径必须存在
  - 建议使用绝对路径
  - 必须包含有效的模型文件

### 可选参数

#### `--device`
- **类型**: `DeviceType` 枚举
- **默认值**: `DeviceType.NPU`
- **可选值**:
  - `npu`: 昇腾NPU设备
  - `cpu`: CPU设备
- **描述**: 指定运行分析的目标设备。

#### `--pattern`
- **类型**: `List[str]`
- **默认值**: `["*"]`
- **描述**: 要分析的层名称模式列表。
- **示例**:
  ```bash
  --pattern "*linear*" "attention.*" "mlp.*"
  ```
- **说明**:
  - 支持通配符匹配
  - 多个模式用空格分隔
  - 默认分析所有层

#### `--metrics`
- **类型**: `str`
- **默认值**: `"std"`
- **可选值**: `"std"`, `"quantile"`, `"kurtosis"`
- **描述**: 分析使用的度量算法。
- **详细说明**: 见下文"分析算法说明"

#### `--calib_dataset`
- **类型**: `str`
- **默认值**: `"boolq.jsonl"`
- **描述**: 校准数据集文件路径或lab_calib中文件名。
- **支持格式**: `.json`, `.jsonl`
- **路径规则**:
  - 如果是相对路径，会在 `lab_calib` 目录中查找
  - 如果是绝对路径，直接使用指定路径
- **数据格式要求**:
  - JSON格式: `{"text": "样本文本", "label": "标签"}`
  - JSONL格式: 每行一个JSON对象

#### `--topk`
- **类型**: `int`
- **默认值**: `15`
- **描述**: 输出最敏感的层数量。
- **限制**: 必须是正整数
- **建议值**: 10-20（经验值，仅供参考）
- **注意**： 实际回退层受推理引擎实现限制，与输出可能存在差异

#### `--trust_remote_code`
- **类型**: `bool`
- **默认值**: `False`
- **描述**: 是否信任远程代码。
- **安全说明**: 仅在确认代码安全时设置为True

## 分析算法说明

### 1. std (Standard Deviation) - 标准差算法

#### 算法原理
- 计算激活值的最大值、最小值和标准差。
- 使用公式: `score = max(|max_value|, |min_value|) / std`。
- 反映数据的变异程度和范围。

#### 适用场景
- **推荐用于**: 大多数常规量化场景
- **优势**:
  - 计算简单，性能好
  - 对数据分布变化敏感
  - 直观反映数据波动性
- **特点**:
  - 标准差越大，score越小（表示该层对量化更不敏感）
  - 数据范围越大，score越大（表示该层对量化更敏感）


### 2. quantile (Quantile-based) - 分位数算法

#### 算法原理
- 计算激活值的第1/4和第3/4分位数。
- 使用公式: `score = 2 * max_abs / 254 / (Q3 - Q1)`。
- 基于四分位距(IQR)评估分布特征。

#### 适用场景
- **推荐用于**: 需要考虑数据分布尾部的场景
- **优势**:
  - 对异常值不敏感
  - 反映数据分布的稳健性
  - 适合量化精度要求较高的场景
- **特点**:
  - IQR越大，score越小（表示分布越分散，对量化越不敏感）
  - 数据绝对值越大，score越大（表示该层对量化越敏感）


### 3. kurtosis (Kurtosis-based) - 峰度算法

#### 算法原理
- 计算激活值的峰度(Kurtosis)。
- 峰度公式: `kurtosis = E[(X-μ)^4] / σ^4 - 3`。
- 反映数据分布的峰态特征。

#### 适用场景
- **推荐用于**: 分析数据分布形态的场景
- **优势**:
  - 能识别分布的尖峰程度
  - 对极端值敏感
  - 适用于需要精细控制的量化场景
- **特点**:
  - 峰度值越大，表示分布越尖峭，对量化越敏感
  - 峰度值接近0，表示分布接近正态，越不敏感


## 使用示例

### 基本使用
```bash
# 指定分析算法和数据集
msmodelslim analyze \
    --model_type Qwen2.5-7B-Instruct \
    --model_path /path/to/qwen2.5-model \
    --metrics quantile \
    --calib_dataset bool.jsonl \
    --topk 20 \
    --device cpu
```

### 自定义层模式

```bash
# 只分析注意力层和MLP层
msmodelslim analyze \
    --model_type Qwen2.5-7B-Instruct \
    --model_path /path/to/qwen2.5-model \
    --pattern "*attention*" "*mlp*" \
    --metrics std
```

### 完整配置示例

```bash
msmodelslim analyze \
    --model_type Qwen2.5-7B-Instruct \
    --model_path /path/to/qwen2.5-model \
    --device npu \
    --pattern "*.down_proj" "*.o_proj"\
    --metrics kurtosis \
    --calib_dataset /path/to/calibration_data.jsonl \
    --topk 15 \
    --trust_remote_code false
```

## 输出说明

### 控制台输出
```
以上面的完整配置为例，控制台输出如下：
===========LOAD MODEL===========
Load model Qwen2.5-7B-Instruct from /path/to/model to npu success.

===========RUN ANALYSIS===========
    ==========ANALYSIS: Starting Layer Analysis==========
    Analysis metrics: kurtosis
    Layer patterns: ['*.down_proj', '*.o_proj']
    Loading calibration dataset: /path/to/calibration_data.jsonl
    Loaded 48 calibration samples
    Found 56 target layers matching patterns
    Using analysis metrics: kurtosis
    ==========ANALYSIS: Collecting Layer Statistics==========
    Running model inference on 48 calibration samples
    Processing calibration data: 100%
    Computing kurtosis scores: 100%
    ==========ANALYSIS: Analysis Complete==========
    === Layer Analysis Results (kurtosis method) ===
    Patterns analyzed: ['*.down_proj', '*.o_proj']
    Total layers analyzed: 56
    Layer Sensitivity Scores (higher score = more sensitive to quantization):
    ...

    === YAML Format for quantization ===
    === End of YAML Format ===
===========ANALYSIS COMPLETE===========
```

## 常见问题及解决方案
### 问题现象：如何选择合适的分析算法？
**解决方案**：
根据不同的使用场景选择对应的算法：
- **新手用户**：推荐使用默认的`std`算法，计算简单且性能良好。
- **追求量化精度**：建议使用`quantile`算法，对异常值更稳健。
- **深入分析数据分布**：推荐使用`kurtosis`算法，能识别分布形态特征。

### 问题现象：校准数据集文件格式错误或无法读取。
**解决方案**：
1. 确认文件格式为支持的JSON或JSONL格式。
2. 确保每条记录包含必要的字段。
3. 验证文件路径是否正确。

### 问题现象：分析结果如何应用到量化配置中？
**解决方案**：
1. 将高敏感度层加入量化禁用列表，避免这些层被量化。
2. 对中等敏感度层使用较低的量化精度（如8bit替代4bit）。
3. 根据分析结果调整量化策略，实现精度与性能的最佳平衡。