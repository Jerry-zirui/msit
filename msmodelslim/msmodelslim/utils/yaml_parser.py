import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import List

from ascend_utils.common.security import get_valid_read_path
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier, AntiOutlierConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig


@dataclass
class Metadata:
    config_id: str
    score: float
    verified_model_types: List[str]  # e.g., ['Llama3.1-70B', 'Qwen2.5-72B']
    label: dict     # e.g., {'w_bit': 8, 'a_bit': 8, 'is_sparse': True, 'kv_cache': True}


@dataclass
class QuantizationConfig:
    tokenizer_cfg: dict = None
    model_cfg: dict = None

    #anti
    anti_cfg: AntiOutlierConfig = None
    anti_params: dict = None

    #calib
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
    device_map: str = ""    # low-level device map for model parallelism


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


class YamlParser():
    def __init__(self, config_path: str):
            # Load all configs from modelType subdirectories
        self.config_path = get_valid_read_path(config_path, is_dir=True)
        self.config_path = Path(config_path)
        
        self._sorted_configs: Dict[str, List[ConfigTask]] = {}  # [modelType] -> List[ConfigTask]
        self.task_by_name: Dict[str, Dict[str, ConfigTask]] = {}    # [modelType][config_id] -> ConfigTask

        for model_type_dir in self.config_path.glob("*"):
            if model_type_dir.is_dir():
                for config_file in model_type_dir.glob("*.yaml"):
                    self._load_config(config_file, model_type_dir.name)

               # Prepare sorted list for iteration
        for model_type, configs in self.task_by_name.items():
            self._sorted_configs[model_type] = sorted(
                configs.values(),
                key=lambda x: (-x.metadata.score, x.metadata.config_id)
            )
    def _load_config(self, path: Path, model_type: str):
        """Load configuration from a YAML file"""
        with open(path, 'r') as f:
            configs = yaml.safe_load_all(f)
            for config_data in configs:
                config = ConfigTask(
                    metadata=Metadata(**config_data['metadata']),
                    specific=load_specific_config(config_data['spec'])
                )
                self.ta
                # Keep highest score for duplicate config_ids
                model_tasks = self.task_by_name.get(model_type)
                if model_tasks is None:
                    model_tasks = {}
                    self.task_by_name[model_type] = model_tasks

                existing = model_tasks.get(config.metadata.config_id)
                if not existing or config.metadata.score > existing.metadata.score:
                    self.task_by_name[model_type][config.metadata.config_id] = config

