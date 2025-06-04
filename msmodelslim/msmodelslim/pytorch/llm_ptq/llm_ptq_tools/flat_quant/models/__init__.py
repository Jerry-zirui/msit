# 导入所有桥接器以确保它们被注册
from .qwen import QwenStructureBridge
from .llama import LlamaStructureBridge
from .default import DefaultStructureBridge

# 导出注册器相关功能
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_bridge_registry import (
    model_bridge_registry,
    get_model_bridge,
    register_model_bridge,
    ModelMatcher,
    ConfigMatcher,
    ModuleNameMatcher,
    ClassNameMatcher,
    CompositeMatcher
)

__all__ = [
    # 桥接器类
    'QwenStructureBridge',
    'LlamaStructureBridge',
    'DefaultStructureBridge',
    
    # 注册器功能
    'model_bridge_registry',
    'get_model_bridge',
    'register_model_bridge',
    
    # 匹配器类
    'ModelMatcher',
    'ConfigMatcher', 
    'ModuleNameMatcher',
    'ClassNameMatcher',
    'CompositeMatcher'
]
