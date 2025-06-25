import shutil
import logging

from abc import ABC, abstractmethod


class BaseReporter(ABC):
    def __init__(self):
        self.logger = self._init_logger()

    @staticmethod
    def _init_logger():
        local_logger = logging.getLogger(__name__)
        local_logger.setLevel(logging.INFO)
        local_logger.propagate = False

        if not local_logger.handlers:
            stream_handler = logging.StreamHandler()
            formatter = logging.Formatter("%(message)s")
            stream_handler.setFormatter(formatter)
            local_logger.addHandler(stream_handler)
        return local_logger
    
    @abstractmethod
    def report(self, data):
        pass
    
    def print_title(self, title: str, fillchar="="):
        cols, _ = shutil.get_terminal_size()
        self.logger.error(f" {title} ".center(cols, fillchar))
