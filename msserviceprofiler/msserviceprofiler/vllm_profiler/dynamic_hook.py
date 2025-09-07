# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
from typing import Tuple, List, Optional, Callable, Dict, Any
from .utils import logger
from .module_hook import VLLMHookerBase, import_object_from_string, apply_hooks
from .registry import (
    clear_hook_registry,
    get_hook_registry,
    get_builtin_cache,
    set_builtin_cache
)    


class DynamicHooker(VLLMHookerBase):
    """用于在运行时基于配置注册的 Hooker。"""
    def __init__(self, hook_list: List[Tuple[str, str]], hook_func: Callable,
                 min_version: Optional[str], max_version: Optional[str], caller_filter: Optional[str]):
        super().__init__()
        self.vllm_version = (min_version, max_version)
        self.applied_hook_func_name = getattr(hook_func, "__name__", str(hook_func))
        self.hook_list = list(hook_list)
        self.caller_filter = caller_filter
        self.hook_func = hook_func

    def init(self):
        points = [import_object_from_string(import_path, func_path) for import_path, func_path in self.hook_list]
        self.do_hook(
            hook_points=points,
            profiler_func_maker=lambda ori_func: lambda *args, **kwargs: self.hook_func(ori_func, *args, **kwargs),
            pname=self.caller_filter,
        )


def register_dynamic_hook(hook_list: List[Tuple[str, str]], hook_func: Callable,
                          min_version: Optional[str] = None, max_version: Optional[str] = None,
                          caller_filter: Optional[str] = None):
    """注册一个基于配置文件的动态 Hooker"""
    hooker = DynamicHooker(hook_list, hook_func, min_version, max_version, caller_filter)
    hooker.register()
    return hooker


def make_default_time_hook(domain: str, name: str) -> Callable:
    """生成一个默认的耗时统计 hook 处理函数。"""
    try:
        from ms_service_profiler import Profiler, Level
    except Exception:
        # 若外部环境缺少依赖，兜底为无操作
        def _noop(original_func, *args, **kwargs):
            return original_func(*args, **kwargs)
        return _noop

    def _default(original_func, *args, **kwargs):
        prof = Profiler(Level.INFO).domain(domain).span_start(name)
        ret = original_func(*args, **kwargs)
        prof.span_end()
        return ret

    return _default


class ConfigParser:
    """配置解析器，负责解析YAML配置文件"""
    
    def __init__(self):
        self._yaml_available = self._check_yaml_availability()
    
    def _check_yaml_availability(self):
        try:
            import yaml  # type: ignore
            return True
        except ImportError:
            logger.warning(f"PyYAML is not installed, ignore YAML configuration")
            return False
    
    def parse(self, path: str) -> Optional[Dict[str, Any]]:
        """解析YAML配置文件"""
        if not self._yaml_available:
            return None
            
        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                return data
        except FileNotFoundError:
            logger.warning(f"Configuration file does not exist: {path}")
            return None
        except Exception as e:
            logger.error(f"Failed to load YAML: {e}")
            return None


class ConfigExtractor:
    """配置提取器，负责从配置数据中提取hook配置"""
    
    def extract(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """从配置数据中提取hook配置列表"""
        hooks_cfg = []

        if any(k in data for k in ("custom", "fixed")):
            custom_list = data.get("custom") or []
            fixed_list = data.get("fixed") or []
            hooks_cfg = self._process_custom_fixed_lists(custom_list, fixed_list)
        else:
            logger.warning("Configuration file missing custom/fixed list structure")
        
        return hooks_cfg
    
    def _process_custom_fixed_lists(self, custom_list: List, fixed_list: List) -> List[Dict[str, Any]]:
        """处理custom和fixed列表"""
        if not isinstance(custom_list, list) or not isinstance(fixed_list, list):
            logger.warning("Configuration file custom / fixed should be lists")
            return []
        
        # 标记 custom / fixed 以便后续处理
        for it in custom_list:
            if isinstance(it, dict):
                it["__is_custom"] = True
        for it in fixed_list:
            if isinstance(it, dict):
                it["__is_custom"] = False
        
        return list(custom_list) + list(fixed_list)


class HookPointNormalizer:
    """Hook点标准化器，负责将配置项转换为标准格式"""
    
    def normalize(self, item: Dict[str, Any]) -> List[Tuple[str, str]]:
        """将配置项标准化为 [(import_path, attr_path), ...] 列表"""
        points: List[Tuple[str, str]] = []
        
        if "points" in item and isinstance(item.get("points"), list):
            for p in item["points"]:
                mod, sym = p.get("module"), p.get("symbol")
                if mod and sym:
                    points.append((mod, sym))
        else:
            mod, sym = item.get("module"), item.get("symbol")
            if mod and sym:
                points.append((mod, sym))
                
        return points


class HandlerResolver:
    """Handler解析器，负责根据配置解析合适的handler函数"""
    
    def __init__(self, prefer_builtin: bool = True):
        self.prefer_builtin = prefer_builtin
    
    def resolve(self, item: Dict[str, Any], points: List[Tuple[str, str]]) -> Callable:
        """根据配置解析handler函数"""
        is_custom = bool(item.get("__is_custom", False))
        
        # 获取默认 domain/name
        domain = item.get("domain") or "Custom"
        name = item.get("name") or (points[0][1] if points else "custom")
        
        handler_val = item.get("handler")
        handler_lower = handler_val.lower() if isinstance(handler_val, str) else None
        
        if is_custom:
            return self._resolve_custom_handler(handler_lower, handler_val, domain, name)
        else:
            return self._resolve_fixed_handler(handler_lower, handler_val, points, domain, name)
    
    def _resolve_custom_handler(self, handler_lower: Optional[str], handler_val: Any, 
                               domain: str, name: str) -> Callable:
        """解析custom类型的handler"""
        if handler_lower is None or handler_lower == "timer":
            return make_default_time_hook(domain, name)
        elif handler_lower == "builtin":
            logger.warning("Custom handler not support builtin, fallback to timer")
            return make_default_time_hook(domain, name)
        elif isinstance(handler_val, str) and ":" in handler_val:
            return self._resolve_custom_string_handler(handler_val, domain, name)
        else:
            return make_default_time_hook(domain, name)
    
    def _resolve_fixed_handler(self, handler_lower: Optional[str], handler_val: Any, 
                              points: List[Tuple[str, str]], domain: str, name: str) -> Callable:
        """解析fixed类型的handler"""
        if handler_lower is None or handler_lower == "builtin":
            builtin_handler = self._find_builtin_handler(points) if self.prefer_builtin else None
            if builtin_handler is not None:
                return builtin_handler
            logger.info(f"Built-in handler not found, fixed point final fallback to timer: {points}")
            return make_default_time_hook(domain, name)
        elif handler_lower == "timer":
            return make_default_time_hook(domain, name)
        elif isinstance(handler_val, str) and ":" in handler_val:
            return self._resolve_custom_string_handler_with_fallback(handler_val, points, domain, name)
        else:
            # 未知值，按默认 builtin 策略
            builtin_handler = self._find_builtin_handler(points) if self.prefer_builtin else None
            return builtin_handler or make_default_time_hook(domain, name)
    
    def _resolve_custom_string_handler(self, handler_val: str, domain: str, name: str) -> Callable:
        """解析自定义字符串handler"""
        mod, func_name = handler_val.split(":", 1)
        try:
            mod_obj = importlib.import_module(mod)
            handler_func = getattr(mod_obj, func_name, None)
            if handler_func is None:
                raise AttributeError(f"找不到 {handler_val}")
            return handler_func
        except Exception as e:
            logger.warning(f"Failed to import custom handler: {e}, fallback to timer", e)
            return make_default_time_hook(domain, name)
    
    def _resolve_custom_string_handler_with_fallback(self, handler_val: str, 
                                                    points: List[Tuple[str, str]], 
                                                    domain: str, name: str) -> Callable:
        """解析自定义字符串handler，失败时尝试回退到builtin"""
        try:
            return self._resolve_custom_string_handler(handler_val, domain, name)
        except Exception as e:
            logger.warning(f"load custom handler failed: {e}, trying to fallback to builtin")
            builtin_handler = self._find_builtin_handler(points) if self.prefer_builtin else None
            if builtin_handler is not None:
                return builtin_handler
            logger.info(f"Built-in handler not found, fixed point final fallback to timer: {points}")
            return make_default_time_hook(domain, name)
    
    def _find_builtin_handler(self, points: List[Tuple[str, str]]) -> Optional[Callable]:
        """查找内置handler"""
        for h in get_builtin_cache():
            try:
                if not hasattr(h, "hook_list"):
                    continue
                if any(p in getattr(h, "hook_list", []) for p in points):
                    func = getattr(h, "hook_func", None)
                    if func is not None:
                        return func
            except Exception:
                continue
        return None


class ConfigApplier:
    """配置应用器，负责应用配置化的hook设置"""
    
    def __init__(self, prefer_builtin: bool = True):
        self.prefer_builtin = prefer_builtin
        self.parser = ConfigParser()
        self.extractor = ConfigExtractor()
        self.normalizer = HookPointNormalizer()
        self.resolver = HandlerResolver(prefer_builtin)
    
    def apply_config(self, config_path: str) -> bool:
        """加载并应用配置化的打点"""
        # 解析配置
        data = self.parser.parse(config_path)
        if not data:
            logger.info(f"Configuration file not found or cannot be parsed: {config_path}, skip configuration application")
            return False
        
        # 提取hook配置
        hooks_cfg = self.extractor.extract(data)
        if not hooks_cfg:
            logger.warning("No valid hook configuration found in configuration file")
            return False
        
        # 缓存当前已存在的（通常是内置）hookers，便于查找复用
        set_builtin_cache(list(get_hook_registry()))
        
        # 清空注册表，随后仅注册配置中声明的点位
        clear_hook_registry()
        
        # 处理每个配置项
        for item in hooks_cfg:
            self._process_config_item(item)
        
        # 应用当前注册表（仅动态注册的内容）
        apply_hooks()
        return True
    
    def _process_config_item(self, item: Dict[str, Any]):
        """处理单个配置项"""
        # 标准化hook点
        points = self.normalizer.normalize(item)
        if not points:
            return
        
        # 确定是否为custom
        is_custom = bool(item.get("__is_custom", False))
        
        # 确定版本约束
        if is_custom:
            min_v, max_v = None, None
        else:
            min_v, max_v = item.get("min_version"), item.get("max_version")
        
        # 获取caller filter
        caller = item.get("caller_filter")
        
        # 解析handler
        hook_func = self.resolver.resolve(item, points)
        
        # 注册动态hook
        register_dynamic_hook(points, hook_func, min_v, max_v, caller)


def apply_hooks_with_config(config_path: str, prefer_builtin: bool = True):
    """加载并应用配置化的打点"""
    applier = ConfigApplier(prefer_builtin)
    return applier.apply_config(config_path)
