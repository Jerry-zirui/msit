import yaml
from msmodelslim.utils.yaml_parser import YamlParser

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Generator, List

from ascend_utils.common.security import get_valid_read_path
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier, AntiOutlierConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig
from msmodelslim.naive_quantization.practice_interface import NaiveQuantizationInterface

    

class PracticeDatabase(AutoTuningInterface, NaiveQuantizationInterface, YamlParser):

    def check_model_type(self, model_type: str) -> bool:
        """Check if model type exists"""
        return model_type in self.task_by_name

    def check_config_id(self, model_type: str, config_id: str) -> bool:
        """Check if config ID exists for the model type"""
        return config_id in self.task_by_name.get(model_type, {})

    def add_task(self, config_path: str) -> bool:
        # TODO: to be realized
        return True

    def get_task_by_name(self, model_type, config_id: str) -> ConfigTask:
        if model_type not in self.task_by_name:
            raise ValueError(f"Model type {model_type} not found")
        if config_id not in self.task_by_name[model_type]:
            raise ValueError(f"ConfigTask {config_id} not found")
        return self.task_by_name[model_type][config_id]

    def get_task_by_path(self, config_path: str) -> ConfigTask:
        config_path = get_valid_read_path(config_path, extensions=['yaml', 'yml'])
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
            config_task = ConfigTask(
                    metadata=Metadata(**config_data['metadata']),
                    specific=load_specific_config(config_data['spec'])
                )
        return config_task

    def iter_task(self, model_type) -> Generator[ConfigTask, None, None]:
        if model_type not in self._sorted_configs:
            raise ValueError(f"Model type {model_type} not found")

        for config in self._sorted_configs[model_type]:
            yield config
