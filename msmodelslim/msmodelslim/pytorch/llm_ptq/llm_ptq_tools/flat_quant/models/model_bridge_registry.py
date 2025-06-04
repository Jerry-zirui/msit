from typing import Dict, Type, Optional, Union, List
import re
from abc import ABC, abstractmethod
from torch.nn import Module

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import ModelStructureBridge


class ModelMatcher(ABC):
    """模型匹配器抽象基类，用于判断模型是否匹配特定的桥接器"""
    
    @abstractmethod
    def match(self, model: Module) -> bool:
        """判断模型是否匹配
        
        Args:
            model: 要检查的模型
            
        Returns:
            bool: 是否匹配
        """
        pass


class ConfigMatcher(ModelMatcher):
    """基于模型配置的匹配器"""
    
    def __init__(self, config_patterns: Dict[str, Union[str, List[str]]]):
        """初始化配置匹配器
        
        Args:
            config_patterns: 配置模式字典，键为配置属性名，值为期望的值或值列表
                例如: {"model_type": "qwen", "architectures": ["QwenLMHeadModel"]}
        """
        self.config_patterns = config_patterns
    
    def match(self, model: Module) -> bool:
        """基于模型配置进行匹配"""
        config = getattr(model, 'config', None)
        if config is None:
            return False
            
        for attr_name, expected_values in self.config_patterns.items():
            if not hasattr(config, attr_name):
                return False
                
            attr_value = getattr(config, attr_name)
            
            # 如果期望值是列表，检查属性值是否在列表中
            if isinstance(expected_values, list):
                if attr_value not in expected_values:
                    return False
            else:
                # 如果期望值是字符串，可以支持正则匹配
                if isinstance(expected_values, str) and isinstance(attr_value, str):
                    if not re.match(expected_values, attr_value, re.IGNORECASE):
                        return False
                elif attr_value != expected_values:
                    return False
                    
        return True


class ModuleNameMatcher(ModelMatcher):
    """基于模块名称的匹配器"""
    
    def __init__(self, module_patterns: List[str], match_all: bool = True):
        """初始化模块名称匹配器
        
        Args:
            module_patterns: 模块名称模式列表，支持正则表达式
            match_all: 是否需要匹配所有模式，False表示匹配任一模式即可
        """
        self.module_patterns = module_patterns
        self.match_all = match_all
    
    def match(self, model: Module) -> bool:
        """基于模块名称进行匹配"""
        module_names = [name for name, _ in model.named_modules()]
        
        if self.match_all:
            # 需要匹配所有模式
            for pattern in self.module_patterns:
                if not any(re.search(pattern, name) for name in module_names):
                    return False
            return True
        else:
            # 匹配任一模式即可
            for pattern in self.module_patterns:
                if any(re.search(pattern, name) for name in module_names):
                    return True
            return False


class ClassNameMatcher(ModelMatcher):
    """基于模型类名的匹配器"""
    
    def __init__(self, class_patterns: List[str]):
        """初始化类名匹配器
        
        Args:
            class_patterns: 类名模式列表，支持正则表达式
        """
        self.class_patterns = class_patterns
    
    def match(self, model: Module) -> bool:
        """基于模型类名进行匹配"""
        class_name = model.__class__.__name__
        return any(re.match(pattern, class_name, re.IGNORECASE) for pattern in self.class_patterns)


class CompositeMatcher(ModelMatcher):
    """组合匹配器，支持多个匹配器的逻辑组合"""
    
    def __init__(self, matchers: List[ModelMatcher], logic: str = "AND"):
        """初始化组合匹配器
        
        Args:
            matchers: 匹配器列表
            logic: 逻辑操作，"AND" 或 "OR"
        """
        self.matchers = matchers
        self.logic = logic.upper()
        if self.logic not in ["AND", "OR"]:
            raise ValueError("logic must be 'AND' or 'OR'")
    
    def match(self, model: Module) -> bool:
        """组合匹配逻辑"""
        if not self.matchers:
            return False
            
        if self.logic == "AND":
            return all(matcher.match(model) for matcher in self.matchers)
        else:  # OR
            return any(matcher.match(model) for matcher in self.matchers)


class ModelBridgeRegistry:
    """模型桥接器注册器，负责管理和自动选择合适的桥接器"""
    
    def __init__(self):
        self._registry: List[tuple[ModelMatcher, Type[ModelStructureBridge]]] = []
        self._priority_registry: List[tuple[int, ModelMatcher, Type[ModelStructureBridge]]] = []
    
    def register(self, 
                 bridge_class: Type[ModelStructureBridge], 
                 matcher: ModelMatcher,
                 priority: int = 0):
        """注册桥接器
        
        Args:
            bridge_class: 桥接器类
            matcher: 模型匹配器
            priority: 优先级，数值越大优先级越高
        """
        if not issubclass(bridge_class, ModelStructureBridge):
            raise TypeError(f"bridge_class must be a subclass of ModelStructureBridge, got {bridge_class}")
        
        # 插入到适当位置以保持优先级排序
        entry = (priority, matcher, bridge_class)
        inserted = False
        for i, (p, _, _) in enumerate(self._priority_registry):
            if priority > p:
                self._priority_registry.insert(i, entry)
                inserted = True
                break
        if not inserted:
            self._priority_registry.append(entry)
        
        # 同时保持旧的注册表格式以向后兼容
        self._registry.append((matcher, bridge_class))
    
    def register_by_config(self, 
                          bridge_class: Type[ModelStructureBridge],
                          config_patterns: Dict[str, Union[str, List[str]]],
                          priority: int = 0):
        """通过配置模式注册桥接器
        
        Args:
            bridge_class: 桥接器类
            config_patterns: 配置模式字典
            priority: 优先级
        """
        matcher = ConfigMatcher(config_patterns)
        self.register(bridge_class, matcher, priority)
    
    def register_by_class_name(self, 
                              bridge_class: Type[ModelStructureBridge],
                              class_patterns: List[str],
                              priority: int = 0):
        """通过类名模式注册桥接器
        
        Args:
            bridge_class: 桥接器类
            class_patterns: 类名模式列表
            priority: 优先级
        """
        matcher = ClassNameMatcher(class_patterns)
        self.register(bridge_class, matcher, priority)
    
    def register_by_module_names(self, 
                                bridge_class: Type[ModelStructureBridge],
                                module_patterns: List[str],
                                match_all: bool = True,
                                priority: int = 0):
        """通过模块名称模式注册桥接器
        
        Args:
            bridge_class: 桥接器类
            module_patterns: 模块名称模式列表
            match_all: 是否需要匹配所有模式
            priority: 优先级
        """
        matcher = ModuleNameMatcher(module_patterns, match_all)
        self.register(bridge_class, matcher, priority)
    
    def get_bridge(self, model: Module, config: dict = None) -> ModelStructureBridge:
        """获取匹配的桥接器实例
        
        Args:
            model: 要处理的模型
            config: 可选的配置字典
            
        Returns:
            ModelStructureBridge: 匹配的桥接器实例
            
        Raises:
            ValueError: 当没有找到匹配的桥接器时
        """
        # 按优先级顺序查找匹配的桥接器
        for priority, matcher, bridge_class in self._priority_registry:
            if matcher.match(model):
                return bridge_class(model, config)
        
        raise ValueError(f"No matching bridge found for model {model.__class__.__name__}. "
                        f"Please register a suitable bridge for this model type.")
    
    def get_bridge_class(self, model: Module) -> Optional[Type[ModelStructureBridge]]:
        """获取匹配的桥接器类（不实例化）
        
        Args:
            model: 要处理的模型
            
        Returns:
            Optional[Type[ModelStructureBridge]]: 匹配的桥接器类，如果没有找到则返回None
        """
        for priority, matcher, bridge_class in self._priority_registry:
            if matcher.match(model):
                return bridge_class
        return None
    
    def list_registered_bridges(self) -> List[tuple[int, str, Type[ModelStructureBridge]]]:
        """列出所有已注册的桥接器
        
        Returns:
            List[tuple[int, str, Type[ModelStructureBridge]]]: 优先级、匹配器描述、桥接器类的元组列表
        """
        result = []
        for priority, matcher, bridge_class in self._priority_registry:
            matcher_desc = f"{matcher.__class__.__name__}"
            if hasattr(matcher, 'config_patterns'):
                matcher_desc += f"({matcher.config_patterns})"
            elif hasattr(matcher, 'class_patterns'):
                matcher_desc += f"({matcher.class_patterns})"
            elif hasattr(matcher, 'module_patterns'):
                matcher_desc += f"({matcher.module_patterns})"
            result.append((priority, matcher_desc, bridge_class))
        return result
    
    def clear(self):
        """清空注册表"""
        self._registry.clear()
        self._priority_registry.clear()


# 全局注册器实例
model_bridge_registry = ModelBridgeRegistry()


def register_model_bridge(bridge_class: Type[ModelStructureBridge], 
                         matcher: ModelMatcher,
                         priority: int = 0):
    """便利函数：注册模型桥接器
    
    Args:
        bridge_class: 桥接器类
        matcher: 模型匹配器
        priority: 优先级
    """
    model_bridge_registry.register(bridge_class, matcher, priority)


def get_model_bridge(model: Module, config: dict = None) -> ModelStructureBridge:
    """便利函数：获取模型桥接器
    
    Args:
        model: 要处理的模型
        config: 可选的配置字典
        
    Returns:
        ModelStructureBridge: 匹配的桥接器实例
    """
    return model_bridge_registry.get_bridge(model, config)