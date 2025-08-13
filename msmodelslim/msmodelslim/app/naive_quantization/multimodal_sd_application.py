# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from pathlib import Path
from typing import Callable, Optional, Type
from easydict import EasyDict
from msmodelslim.infra.multimodal_sd_dataset_loader import DumpDatasetLoader
from msmodelslim.app.naive_quantization.application import NaiveQuantizationApplication
from msmodelslim.app.naive_quantization.practice_interface import PracticeManagerInterface
from msmodelslim.app.quant_service import DatasetLoaderInterface, load_quant_service_cls
from msmodelslim.app.base import QuantType
from msmodelslim.app.base.model import BaseModel
from msmodelslim.app.base.const import DeviceType

class MultimodalQuantizationApplication(NaiveQuantizationApplication):
    """多模态模型量化应用"""
    
    def __init__(self, 
                 dataset_loader: DatasetLoaderInterface,
                 practice_manager: PracticeManagerInterface,
                 model_factory: Callable[[str], Type[BaseModel]]):
        super().__init__(dataset_loader, practice_manager, model_factory)
    
    def quant(self,
              model_type: str,
              pipeline_path: Path,
              save_path: Path,
              device: DeviceType = DeviceType.NPU,
              quant_type: Optional[QuantType] = None,
              config_path: Optional[Path] = None,
              trust_remote_code: bool = False,
              calib_config: Optional[dict] = None,
              **kwargs):
        """
        多模态模型量化入口
        """
        # 加载多模态模型
        model = self.model_factory(model_type)(
            model_type=model_type,
            pipeline_path=pipeline_path,
            device=device,
            trust_remote_code=trust_remote_code,
            calib_config=EasyDict(calib_config)
        )
        
        # 获取校准数据
        if calib_config:
            model.get_calib_dataset(calib_config)
            # 创建dump数据集加载器
            dump_loader = DumpDatasetLoader(dump_data_dir=Path(calib_config.get('dump_data_dir', './dump_data')))
            self.dataset_loader = dump_loader
        
        # 获取量化配置
        quant_config = self.get_best_practice(
            model_type=model.type,
            model_pedigree=model.pedigree,
            quant_type=quant_type,
            config_path=config_path
        )
        
        # 执行量化
        self.quant_service = load_quant_service_cls(quant_config.apiversion)(self.dataset_loader)
        
        # 只量化transformer部分
        transformer_model = model.get_model_for_quantization()
        self.quant_service.quantize(
            model=transformer_model, 
            quant_config=quant_config, 
            save_path=save_path
        )