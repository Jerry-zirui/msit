from abc import ABC, abstractmethod
from typing import Optional, List, Generator


class AutoTuningInterface(ABC):
    @abstractmethod
    def add_task(self, config_path: str) -> bool:
        """Add new configuration from file path"""
        pass
