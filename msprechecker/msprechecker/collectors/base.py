from abc import ABC, abstractmethod


class BaseCollector(ABC):
    @abstractmethod
    def collect(self):
        """Collect system/environment information"""
        pass