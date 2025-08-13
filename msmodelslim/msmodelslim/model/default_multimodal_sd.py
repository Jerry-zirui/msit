# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import abstractmethod
from pathlib import Path
from typing import Any

from msmodelslim.app.base.const import DeviceType
from msmodelslim.app.base.model import BaseModel


class MultimodalModelAdapter(BaseModel):
    """多模态模型适配器基类"""
    
    def __init__(self, 
                 model_type: str,
                 pipeline_path: Path,
                 device: DeviceType = DeviceType.NPU,
                 trust_remote_code: bool = False,
                 **kwargs):
        super().__init__(model_type, pipeline_path, device, trust_remote_code)
        self.pipeline = None
        self.transformer = None
        self._load_pipeline(**kwargs)
    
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
    
    def get_model_for_quantization(self) -> Any:
        """返回用于量化的模型部分"""
        return self._get_transformer()
    
    def get_calib_dataset(self, calib_config: dict) -> Any:
        """返回校准数据集"""
        return self._get_calib_data(calib_config)