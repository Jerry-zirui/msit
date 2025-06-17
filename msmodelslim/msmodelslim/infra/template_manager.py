# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
from pathlib import Path

from msmodelslim.app.auto_tuning.interface.template import TemplateManagerInterface
from msmodelslim.app.quant_service.base import BaseTask, Metadata
from msmodelslim.utils.yaml_database import YamlDatabase


class TemplateManager(TemplateManagerInterface):
    def __init__(self, config_dir: Path):
        self.yaml_database = YamlDatabase(config_dir)

    def get_template_by_name(self, name: str) -> BaseTask:
        if name not in self.yaml_database:
            raise ValueError(f"template {name} not found")
        value = self.yaml_database[name]
        return BaseTask(
            apiversion=value.get('apiversion', 'Unknown'),
            metadata=Metadata(**value['metadata']),
            spec=value['spec'],
        )
