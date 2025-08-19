# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import abstractmethod
from pathlib import Path
from typing import Any, Dict

from msmodelslim.app.base.const import DeviceType
from msmodelslim.app.base.model import BaseModelAdapter


class MultimodalModelAdapter(BaseModelAdapter):
    """多模态模型适配器基类"""

    def __init__(self,
                 model_type: str,
                 model_path: Path,
                 device: DeviceType = DeviceType.NPU,
                 trust_remote_code: bool = False,
                 **kwargs):
        super().__init__(model_type, model_path, device, trust_remote_code)
        self.pipeline = None
        self.transformer = None
        self.model_args = None

        self._get_default_model_args(**kwargs)

    @abstractmethod
    def _set_model_args(self, **kwargs) -> None:
        """设置模型参数，由子类实现"""
        pass

    @abstractmethod
    def _get_default_model_args(self, **kwargs) -> None:
        """加载模型默认参数，由子类实现"""
        pass

    @abstractmethod
    def _load_pipeline(self, **kwargs) -> None:
        """加载完整pipeline，由子类实现"""
        pass

    @abstractmethod
    def _get_transformer(self) -> Any:
        """获取需要量化的transformer部分"""
        pass

    @abstractmethod
    def _get_calib_data(self, calib_config: dict) -> Any:
        """获取校准数据，支持dump机制"""
        pass

    @abstractmethod
    def apply_quantization(self, quant_model_func, quant_config, calib_data):
        """
        应用模型量化的抽象方法，子类需实现具体逻辑

        参数:
            quant_model_func: 量化函数（即api中的quant_model函数）
            quant_config: 量化配置对象
            calib_data: 校准数据
        """
        pass

    def get_model_for_quantization(self) -> Any:
        """返回用于量化的模型部分"""
        return self._get_transformer()

    def get_calib_dataset(self, calib_config: dict) -> Any:
        """返回校准数据集"""
        return self._get_calib_data(calib_config)

    def dump_calib_data(self, dataset_path: str, capture_mode: str):
        self._dump_calib_data(dataset_path, capture_mode)

    def _dump_calib_data(self, dataset_path: str, capture_mode: str):
        """dump校准数据，由子类实现"""
        pass

    def replace_model_args_with_yaml(self, override_config_path: str) -> None:
        """
        从YAML文件加载配置，替换model_args中的同名参数（支持嵌套结构）

        参数:
            override_config_path: YAML配置文件路径
        """
        from ascend_utils.common.security.path import yaml_safe_load
        # 加载YAML配置
        yaml_config = yaml_safe_load(override_config_path)

        if not yaml_config or not isinstance(yaml_config, dict):
            return  # YAML文件为空或格式不正确

        # 递归将 YAML 键中的 "-" 转为 "_"（适配 Namespace 命名规则）
        def _convert_hyphens_to_underscores(data: Any) -> Any:
            if isinstance(data, dict):
                return {k.replace('-', '_'): _convert_hyphens_to_underscores(v) for k, v in data.items()}
            elif isinstance(data, list):
                return [_convert_hyphens_to_underscores(item) for item in data]
            else:
                return data

        # 转换 YAML 键名
        yaml_config = _convert_hyphens_to_underscores(yaml_config)

        # 递归替换参数
        def _recursive_update(target: Any, source: Dict[str, Any]) -> None:
            """递归更新目标对象的属性（支持嵌套字典和对象）"""
            for key, value in source.items():
                # 检查目标是否有该属性/键
                if hasattr(target, key):
                    target_value = getattr(target, key)
                    # 如果源值是字典，且目标值是对象或字典，递归更新
                    if isinstance(value, dict) and (
                            hasattr(target_value, '__dict__') or isinstance(target_value, dict)):
                        _recursive_update(target_value, value)
                    else:
                        # 直接替换属性值
                        setattr(target, key, value)
                # 如果目标是字典，检查是否有该键
                elif isinstance(target, dict) and key in target:
                    target_value = target[key]
                    if isinstance(value, dict) and isinstance(target_value, dict):
                        _recursive_update(target_value, value)
                    else:
                        target[key] = value

        # 从model_args开始递归更新
        _recursive_update(self.model_args, yaml_config)
