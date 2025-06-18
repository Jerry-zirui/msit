# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
from pathlib import Path

import yaml

from ascend_utils.common.security.path import get_valid_write_path, get_write_directory, get_valid_read_path


class YamlDatabase:
    def __init__(self, config_dir: Path, read_only: bool = True):
        """Load all configs from modelType subdirectories"""
        if read_only:
            get_valid_read_path(str(config_dir), is_dir=True)
        else:
            get_write_directory(str(config_dir), write_mode=0o750)
        self.config_dir = config_dir
        self.read_only = read_only

    def values(self):
        """Load values from a YAML directory"""
        for key in self:
            yield self[key]

    def __iter__(self):
        return (config_file.stem for config_file in self.config_dir.glob("*.yaml"))

    def __getitem__(self, item):
        """Load value from a YAML file"""
        if not isinstance(item, str):
            raise TypeError(f"yaml database key must be a string, but got {type(item)}")

        try:
            value_file = self.config_dir / f"{item}.yaml"
            get_valid_read_path(str(value_file), extensions=['yaml', 'yml'])
            with open(value_file, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            raise KeyError(f"yaml database key {item} not found")

    def __setitem__(self, key, value):
        """Save value to a YAML file"""
        if self.read_only:
            raise ValueError(f"yaml database {self.config_dir} is read-only")

        if not isinstance(key, str):
            raise TypeError(f"yaml database key must be a string, but got {type(key)}")

        value_file = self.config_dir / f"{key}.yaml"
        get_valid_write_path(str(value_file), extensions=['yaml', 'yml'], warn_exists=True)
        with open(value_file, 'w') as f:
            yaml.safe_dump(value, f)

    def __contains__(self, item):
        """Check if a YAML file exists"""
        return (self.config_dir / f"{item}.yaml").exists()
