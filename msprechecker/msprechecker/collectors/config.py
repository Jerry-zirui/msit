import json

from .base import BaseCollector
from ..utils import Config

from msguard.security import open_s


class ConfigCollector(BaseCollector):
    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def _load_json(config_path):
        data = {}
        try:
            with open_s(config_path) as f:
                data = json.load(f)
        except Exception:
            pass

        return data
        
    def collect(self):
        ret = {}
        ret['user_config'] = self._load_json(self.config.user_config)
        ret['mindie_env'] = self._load_json(self.config.mindie_env)
        ret['mies_config'] = self._load_json(self.config.mies_config)
        ret['model_config'] = self._load_json(self.config.model_config)
        ret['rank_table'] = self._load_json(self.config.rank_table)
        return ret
