# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from copy import deepcopy
from functools import partial
from typing import Callable, Generator, Type, Optional, List, Tuple, Dict

from tqdm import tqdm

from msmodelslim.app.quant_service.base import BaseTask
from msmodelslim.tools import logger as msmodelslim_logger
from .strategies import BaseTuningStrategy
from ..base import EvaluationDatasetType
from ..model import BaseModelAdapter

MAX_STRATEGY_ITERATION = 50


def get_config_detail(config: BaseTask, path: str) -> object:
    current = config
    for key in path.split("."):
        if hasattr(current, key):
            current = getattr(current, key)
            continue
        if isinstance(current, dict):
            current = current[key]
            continue
        if isinstance(current, list):
            if not key.isdigit():
                raise ValueError(f"path {path} is not a valid path")
            if int(key) >= len(current):
                raise ValueError(f"path {path} is out of range")
            current = current[int(key)]
            continue
        raise ValueError(f"path {path} is not a valid path")
    return current


def set_config_detail(config: BaseTask, path: str, value: object) -> None:
    current = config
    keys = path.split(".")
    for key in keys[:-1]:
        if hasattr(current, key):
            current = getattr(current, key)
            continue
        if isinstance(current, dict):
            current = current[key]
            continue
        if isinstance(current, list):
            if not key.isdigit():
                raise ValueError(f"path {path} is not a valid path")
            if int(key) >= len(current):
                raise ValueError(f"path {path} is out of range")
            current = current[int(key)]
            continue
        raise ValueError(f"path {path} is not a valid path")
    current[keys[-1]] = value


def get_placeholders(template: BaseTask) -> Dict[str, str]:
    placeholders = {}

    def walker(prefix: str, d: object) -> None:
        if isinstance(d, str):
            if d.startswith("${") and d.endswith("}"):
                placeholders[prefix] = d[2:-1]
            return
        if isinstance(d, BaseTask):
            walker('metadata', d.metadata)
            walker('spec', d.spec)
            return
        if isinstance(d, dict):
            for k, v in d.items():
                walker(f"{prefix}.{k}", v)
            return
        if isinstance(d, list):
            for i, v in enumerate(d):
                walker(f"{prefix}.{i}", v)
            return

    walker("", template)
    return placeholders


def parse_strategy(strategy_str: str) -> Tuple[str, int, str]:
    if len(strategy_str.split(":")) < 2:
        raise ValueError("strategy description must be in the format of <name>:<args> or <name>:<stage>:<args>")
    name, strategy_str = strategy_str.split(":", 1)

    if len(strategy_str.split(":")) < 2:
        return name, 0, strategy_str

    stage, args = strategy_str.split(":", 1)
    if not stage.isdigit():
        return name, 0, strategy_str

    return name, int(stage), args


def parse_strategies(variables: Dict[str, str]) -> Tuple[List[Tuple[str, int]], Dict[Tuple[str, int], Dict[str, str]]]:
    strategy_sequence: List[Optional[Tuple[str, int]]] = [None] * len(variables)

    strategy_configs: Dict[Tuple[str, int], Dict[str, str]] = {}
    for prefix, strategy in variables.items():
        name, stage, args = parse_strategy(strategy)
        if stage >= len(strategy_sequence):
            raise ValueError(f"strategy {name} of stage {stage} is out of range")

        if strategy_sequence[stage] and strategy_sequence[stage] != (name, stage):
            raise ValueError(f"strategy {name} of stage {stage} conflicts with {strategy_sequence[stage]}")

        key = (name, stage)
        strategy_sequence[stage] = key
        if key not in strategy_configs:
            strategy_configs[key] = {}
        strategy_configs[key][prefix] = args

    last = 0
    for idx, strategy in enumerate(strategy_sequence):
        if not last:
            if not strategy:
                last = idx
        elif strategy:
            raise ValueError("strategy stage must start from 0 and be continuous")

    last = last or len(strategy_sequence)
    return strategy_sequence[:last], strategy_configs


class TemplateFiller:
    logger = msmodelslim_logger.get_logger()

    def __init__(self, strategy_factory: Callable[[str], Type[BaseTuningStrategy]]):
        self.strategy_factory = strategy_factory
        self.strategies: Optional[List[Tuple[str, int]]] = None
        self.strategy_map: Optional[Dict[Tuple[str, int], BaseTuningStrategy]] = None
        self.strategy_configs: Optional[Dict[Tuple[str, int], Dict[str, str]]] = None
        self.template: Optional[BaseTask] = None

    def init_strategies(self, template: BaseTask) -> None:
        strategies, strategy_map, strategy_configs = self.parse_template(template=template)
        self.strategies = strategies
        self.strategy_map = strategy_map
        self.strategy_configs = strategy_configs
        self.template = template

    def parse_template(self, template: BaseTask) -> Tuple[
        List[Tuple[str, int]], Dict[Tuple[str, int], BaseTuningStrategy], Dict[Tuple[str, int], Dict[str, str]]]:
        placeholders = get_placeholders(template)
        strategies, strategy_configs = parse_strategies(placeholders)

        strategy_map: Dict[Tuple[str, int], BaseTuningStrategy] = {}
        for name, stage in tqdm(strategies, desc="Initializing strategies", unit="Strategy"):
            strategy_map[(name, stage)] = self.strategy_factory(name)(
                kwargs=strategy_configs[(name, stage)],
                config_detail_getter=partial(get_config_detail, config=template))

        return strategies, strategy_map, strategy_configs

    def generator(self,
                  model: BaseModelAdapter,
                  float_result: Dict[EvaluationDatasetType, float],
                  demand: Dict[EvaluationDatasetType, float]
                  ) -> Generator[BaseTask, Optional[Dict[EvaluationDatasetType, float]], None]:
        if not self.strategies or not self.strategy_map or not self.strategy_configs:
            raise ValueError("Strategies must be initialized first")

        # initialize strategy generators
        strategy_generators: Dict[Tuple[str, int], Generator[
            Dict[str, object], Optional[Dict[EvaluationDatasetType, float]], None]] = {
            key: self.strategy_map[key].generator(model, float_result, demand) for key in self.strategies
        }

        # initialize template
        config = deepcopy(self.template)
        for name, stage in self.strategies:
            strategy_generator = strategy_generators[(name, stage)]
            strategy_config = self.strategy_configs[(name, stage)]
            for path, value in strategy_generator.send(None).items():
                if path not in strategy_config:
                    raise ValueError(
                        f"Strategy {name} of stage {stage} must only modify the following paths: {strategy_config.keys()}, not {path}")
                set_config_detail(config, path, value)
        config.metadata.config_id = f"{self.template.metadata.config_id}_base"
        result = yield config

        # search for best config
        for name, stage in tqdm(self.strategies, desc="Searching for best config", unit="Strategy"):
            strategy_generator = strategy_generators[(name, stage)]
            strategy_config = self.strategy_configs[(name, stage)]
            for count in range(MAX_STRATEGY_ITERATION):
                try:
                    setting = strategy_generator.send(result)
                    self.logger.debug(f"Strategy: {name}, stage: {stage}, setting: {setting}")
                    for path, value in setting.items():
                        if path not in strategy_config:
                            raise ValueError(
                                f"Strategy {name} of stage {stage} must only modify the following paths: {strategy_config.keys()}, not {path}")
                        set_config_detail(config, path, value)
                    config.metadata.config_id = f"{self.template.metadata.config_id}_{name}_{stage}_{count}"
                    result = yield config
                except StopIteration:
                    break
            else:
                raise ValueError(
                    f"Strategy {name} of stage {stage} failed to find best config after {MAX_STRATEGY_ITERATION} iterations")
        return
