import os

from .base import BaseCollector


class EnvCollector(BaseCollector):
    ENV_FILTERS = [
        "ASCEND", "MINDIE", "ATB_", "HCCL_", "MIES", 
        "RANKTABLE", "GE_", "TORCH", "ACL_", "NPU_",
        "LCCL_", "LCAL_", "OPS", "INF_"
    ]

    def __init__(self, filter_env: bool = False):
        self.filter_env = filter_env

    def collect(self):
        if self.filter_env:
            return {
                k: v for k, v in os.environ.items() 
                if any(item in k for item in self.ENV_FILTERS)
            }
        return dict(os.environ.items())
