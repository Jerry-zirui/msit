# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
from dataclasses import dataclass

from msmodelslim.app.quant_service.base import BaseTask


@dataclass
class QuantizationConfig:
    tokenizer_cfg: dict = None
    model_cfg: dict = None

    # anti
    anti_cfg: dict = None
    anti_params: dict = None

    # calib
    calib_cfg: dict = None
    calib_params: dict = None
    calib_save_params: dict = None

    # quantization parameters
    batch_size: int = 4
    anti_dataset: str = None
    calib_dataset: str = None


@dataclass
class ConfigTask(BaseTask):
    spec: QuantizationConfig


def load_specific_config(yaml_spec: dict) -> QuantizationConfig:
    """Load specific configuration from YAML spec"""
    config = QuantizationConfig()

    config.tokenizer_cfg = yaml_spec.get('tokenizer_cfg', {})
    config.model_cfg = yaml_spec.get('model_cfg', {})
    config.anti_cfg = yaml_spec.get('anti_cfg', None)
    config.anti_params = yaml_spec.get('anti_params', {})
    config.calib_cfg = yaml_spec.get('calib_cfg', {})
    config.calib_params = yaml_spec.get('calib_params', {})
    config.calib_save_params = yaml_spec.get('calib_save_params', {})
    config.batch_size = yaml_spec.get('batch_size', 4)
    config.anti_dataset = yaml_spec.get('anti_file', None)
    config.calib_dataset = yaml_spec.get('calib_file', 'teacher_qualification')
    return config
