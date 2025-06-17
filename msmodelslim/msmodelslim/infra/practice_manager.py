# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
from abc import ABC
from pathlib import Path
from typing import Dict, Generator, Optional

import yaml

from ascend_utils.common.security import get_valid_read_path
from msmodelslim import logger
from msmodelslim.app.naive_quantization.practice_data import (ConfigTask, CustomizedParams, Metadata,
                                                              load_specific_config)
from msmodelslim.app.naive_quantization.practice_interface import NaiveQuantizationInterface
from msmodelslim.app.naive_quantization import PracticeManagerInterface as nqpm
from msmodelslim.app.quant_service import Metadata, BaseTask
from msmodelslim.utils.yaml_database import YamlDatabase


def convert_dict_to_task(d: dict) -> BaseTask:
    return BaseTask(
        apiversion=d.get('apiversion', 'Unknown'),
        metadata=Metadata(**d['metadata']),
        spec=d['spec']
    )


class PracticeManager(nqpm, ABC):
    def __init__(self, official_config_dir: Path, custom_config_dir: Optional[Path] = None):
        get_valid_read_path(str(official_config_dir), is_dir=True)
        self.official_config_dir = official_config_dir
        if custom_config_dir is not None:
            get_valid_read_path(str(custom_config_dir), is_dir=True)
        self.custom_config_dir = custom_config_dir

        self.official_databases: Dict[str, YamlDatabase] = {
            model_type_dir.name: YamlDatabase(model_type_dir, read_only=True)
            for model_type_dir in self.official_config_dir.iterdir() if model_type_dir.is_dir()
        }

        self.custom_databases: Dict[str, YamlDatabase] = {
            model_type_dir.name: YamlDatabase(model_type_dir, read_only=False)
            for model_type_dir in self.custom_config_dir.iterdir() if model_type_dir.is_dir()
        } if self.custom_config_dir else {}

        # Parse quant_type parameters
        match_result = re.match(r'^w(\d+)a(\d+)(c?8?)(s?)$', quant_type)
        if not match_result:
            raise ValueError(f"Invalid quant_type format: {quant_type}")
        w_bit = int(match_result.group(1))
        a_bit = int(match_result.group(2))
        use_kv_cache = bool(match_result.group(3))
        is_sparse = bool(match_result.group(4))

    def get_task_by_name(self, model_type, config_id: str) -> BaseTask:
        config_id = None
        if model_type in self.custom_databases and config_id in self.custom_databases[model_type]:
            task = self.custom_databases[model_type][config_id]
        elif model_type in self.official_databases and config_id in self.official_databases[model_type]:
            task = self.official_databases[model_type][config_id]
        else:
            raise ValueError(f"Practice {config_id} of ModelType {model_type} not found")

        if config_id != task.metadata.config_id:
            raise ValueError(f"name {config_id} not match practice config_id {task.metadata.config_id}")
        return task

    def get_task_by_path(self, config_path: Path) -> BaseTask:
        get_valid_read_path(str(config_path), extensions=['yaml', 'yml'])
        with open(config_path, 'r') as f:
            return convert_dict_to_task(yaml.safe_load(f))

    def iter_task(self, model_type) -> Generator[BaseTask, None, None]:
        tasks = []
        if model_type in self.custom_databases:
            for value in self.custom_databases[model_type].values():
                tasks.append(convert_dict_to_task(value))
        if model_type in self.official_databases:
            for value in self.official_databases[model_type].values():
                tasks.append(convert_dict_to_task(value))

        if not tasks:
            raise ValueError(f"Model type {model_type} not found in practice repository")

        tasks.sort(key=lambda x: (-x.metadata.score, x.metadata.config_id))
        for task in tasks:
            yield task
