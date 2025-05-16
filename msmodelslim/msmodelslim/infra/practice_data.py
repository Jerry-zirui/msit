from dataclasses import dataclass
from typing import List

from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlierConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig


@dataclass
class Metadata:
    config_id: str
    score: float
    verified_model_types: List[str]  # e.g., ['Llama3.1-70B', 'Qwen2.5-72B']
    label: dict  # e.g., {'w_bit': 8, 'a_bit': 8, 'is_sparse': True, 'kv_cache': True}


@dataclass
class QuantizationConfig:
    tokenizer_cfg: dict = None
    model_cfg: dict = None

    # anti
    anti_cfg: AntiOutlierConfig = None
    anti_params: dict = None

    # calib
    calib_cfg: QuantConfig = None
    calib_params: dict = None
    calib_save_params: dict = None

    # quantization parameters
    batch_size: int = 1
    anti_file: str = None
    calib_file: str = None


@dataclass
class CustomizedParams:
    model_path: str = ""
    save_path: str = ""
    device_type: str = "npu"  # default device type
    device_map: str = ""  # low-level device map for model parallelism


@dataclass
class ConfigTask:
    metadata: Metadata
    specific: QuantizationConfig
    customized_config: CustomizedParams = None


def load_specific_config(yaml_spec: dict) -> QuantizationConfig:
    """Load specific configuration from YAML spec"""
    config = QuantizationConfig()

    config.tokenizer_cfg = yaml_spec.get('tokenizer_cfg', {})
    config.model_cfg = yaml_spec.get('model_cfg', {})
    config.anti_cfg = AntiOutlierConfig(**yaml_spec.get('anti_cfg', {}))
    config.anti_params = yaml_spec.get('anti_params', {})
    config.calib_cfg = QuantConfig(**yaml_spec.get('calib_cfg', {}))
    config.calib_params = yaml_spec.get('calib_params', {})
    config.calib_save_params = yaml_spec.get('calib_save_params', {})
    config.batch_size = yaml_spec.get('batch_size', 1)
    config.anti_file = yaml_spec.get('anti_file', None)
    config.calib_file = yaml_spec.get('calib_file', None)
    return config