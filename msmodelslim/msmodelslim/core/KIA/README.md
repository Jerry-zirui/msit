from networkx.classes import subgraph

# KIA 管理模块

该目录用于管理KIA模块，提供统一的量化接口和实现管理。

## 目录结构

```
KIA/
├── impl/               # 实现模块
│   ├── __init__.py
│   └── qint8.py        # 开源Python实现
│   └── kia_impl_1.so   # 闭源Python实现
│   └── kia_impl_1.pyi  # 闭源Python实现的存根
│   └── kia_impl_2.so   # 闭源Python实现
│   └── kia_impl_2.pyi  # 闭源Python实现的存根
├── manager.py          # 模块管理器
└── __init__.py         # 模块入口
```

## 设计要点

### 1. 接口与实现分离

KIA模块采用接口与实现分离的设计模式，确保系统的灵活性和可扩展性：

- **接口层 (api/)**: 定义统一的量化加速接口，包括各种量化算法和配置
- **实现层 (impl/)**: 提供具体的算法实现，支持多种量化策略
- **管理器 (manager.py)**: 负责接口与实现的动态绑定和管理

### 2. 动态加载实现

通过`KIAManager`类实现动态加载机制：

```python
# 自动加载实现模块
KIAManager.init_module()

# 获取当前加载的模块
module = KIAManager.get_module()
```

**优势：**

- 支持运行时切换不同的实现
- 降低模块间的耦合度
- 便于进行A/B测试和性能对比

### 3. 版本管理

提供完善的版本管理机制，确保API的向后兼容性：

```python
@KIAManager.mark_require_version("1.0.0", "2.0.0")
def some_function():
    # 该函数需要KIA版本在1.0.0-2.0.0之间
    pass
```

**版本检查特性：**

- **定义时检查**: 在函数定义时验证版本兼容性，版本不匹配时，自动给出警告
- **运行时检查**: 在函数调用时再次验证版本，版本不匹配时，抛出RuntimeError异常
- **灵活配置**: 支持最小版本和最大版本范围设置

### 4. 核心功能

#### 量化算法支持

- **SmoothQuant**: 平滑量化算法
- **AWQ**: 激活感知权重量化
- **OSPlus**: 优化的OS+量化
- **IterSmooth**: 迭代平滑量化

#### 子图管理

- **Subgraph**: 基础子图类
- **NormLinearSubgraph**: 归一化线性子图
- **LinearLinearSubgraph**: 线性-线性子图

#### 搜索算法

- **HQQ搜索**: 混合量化搜索
- **GPTQ搜索**: GPTQ量化搜索

## 使用示例

### 基本使用

```python
from torch import nn

from msmodelslim.KIA import KIAManager
from msmodelslim.KIA.api import smooth_quant, AWQConfig, NormLinearSubgraph

# 初始化模块
KIAManager.init_module()
subgraph = NormLinearSubgraph(norm=nn.LayerNorm(10), linear=nn.Linear(in_features=10, out_features=10))
# 使用量化功能
config = AWQConfig()
result = smooth_quant(subgraph, config)
```

### 版本兼容性检查

```python
from msmodelslim.KIA import KIAManager

# 检查当前版本
current_version = KIAManager.get_version()
print(f"Current KIA version: {current_version}")


# 使用版本装饰器
@KIAManager.mark_require_version("1.0.0", "2.0.0")
def my_quantization_function():
    # 该函数需要特定版本的KIA支持
    pass
```

## 扩展开发

### 添加新的实现

1. 在`impl/`目录下创建新的实现文件
2. 在`impl/__init__.py`中注册新模块
3. 更新版本号

### 添加新的API

1. 在`QAL/qapi/`中定义新的接口
2. 在实现层提供对应的实现

## 注意事项

1. **版本兼容性**: 新增功能时需要考虑版本兼容性
2. **错误处理**: 实现层应该提供完善的错误处理机制