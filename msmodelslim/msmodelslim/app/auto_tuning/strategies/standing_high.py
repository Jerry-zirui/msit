# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
from copy import deepcopy
from typing import Generator, Dict, Callable, List

from torch import Tensor

from msmodelslim.app.model import BaseModelAdapter
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.layer_select import LayerSelector
from msmodelslim.tools import logger as msmodelslim_logger
from .base import BaseTuningStrategy
from .factory import Factory
from ... import EvaluationDatasetType

CALIB_DATA = [
    'MSMODELSLIM是昇腾模型压缩工具，一个以加速为目标、压缩为技术、昇腾为根本的亲和压缩工具。'
    '支持训练加速和推理加速，包括模型低秩分解、稀疏训练、训练后量化、量化感知训练等功能，'
    '昇腾AI模型开发用户可以灵活调用Python API接口，对模型进行性能调优，并支持导出不同格式模型，在昇腾AI处理器上运行。',
    'MSMODELSLIM is a tool for model compression, which is a tool for accelerating the target, compressing the technology, '
    'and the fundamental tool of Ascend.'
    'MSMODELSLIM supports training acceleration and inference acceleration, '
    'including model low-rank decomposition, sparse training, post-training quantization, quantization-aware training, etc.'
    'Ascend AI model developers can flexibly call the Python API interface to optimize the model performance '
    'and support exporting different format models that can run on the Ascend AI processor.',
]


def is_demand_satisfied(demand: Dict[EvaluationDatasetType, float], float_result: Dict[EvaluationDatasetType, float],
                        quant_result: Dict[EvaluationDatasetType, float]) -> bool:
    for key, value in demand.items():
        if key not in float_result:
            raise ValueError(f"lack accuracy of dataset {key} in float_result")
        if key not in quant_result:
            raise ValueError(f"lack accuracy of dataset {key} in quant_result")
        if abs(quant_result[key] - float_result[key]) > value:
            return False
    return True


def try_to_convert_type(value: str) -> object:
    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        pass

    return value


def get_calib_tokens(model: BaseModelAdapter, calib_data: List[str]) -> List[List[Tensor]]:
    calib_tokens = []
    for data in calib_data:
        inputs = model.tokenizer(data, return_tensors='pt', add_special_tokens=False)
        calib_tokens.append([inputs.data['input_ids'].to(model.model.device)])
    return calib_tokens


@Factory.register("standing_high")
class StandingHighStrategy(BaseTuningStrategy):
    logger = msmodelslim_logger.get_logger()

    def __init__(self,
                 kwargs: Dict[str, str],
                 config_detail_getter: Callable):
        super().__init__(kwargs, config_detail_getter)

        self.name_of_disable_names = ''
        self.variables_choices: Dict[str, List[object]] = {}
        for variable_name, args in self.kwargs.items():
            if args == 'is_disable_name=True':
                if self.name_of_disable_names:
                    raise ValueError(f"Only one variable can be set as is_disable_name=True")
                self.name_of_disable_names = variable_name
                continue
            if not args.startswith('choices='):
                raise ValueError(f"StandingHighStrategy only support <choices=a|b|c|...>, invalid argument {args}")
            self.variables_choices[variable_name] = [try_to_convert_type(choice) for choice in
                                                     args.split('=', 1)[1].split('|')]
            if not self.variables_choices[variable_name]:
                raise ValueError(f"StandingHighStrategy only support <choices=a|b|c|...>, invalid argument {args}")
        if not self.name_of_disable_names:
            raise ValueError(f"StandingHighStrategy must set one variable as is_disable_name=True")

    def generator(self,
                  model: BaseModelAdapter,
                  float_result: Dict[EvaluationDatasetType, float],
                  demand: Dict[EvaluationDatasetType, float],
                  ) -> Generator[Dict[str, object], Dict[EvaluationDatasetType, float], None]:
        # analyse layers
        calib_tokens = get_calib_tokens(model, CALIB_DATA)
        layer_selector = LayerSelector(model=model.model)
        layer_selector.run(calib_tokens)

        # fill fundamental choices
        choices: Dict[str, object] = {
            variable_name: self.variables_choices[variable_name][0]
            for variable_name in self.variables_choices}

        # if no disable layer can satisfy demand, return
        choices[self.name_of_disable_names] = []
        zero_evaluation = yield choices
        if is_demand_satisfied(demand, float_result, zero_evaluation):
            self.logger.info(f"No disable layer can satisfy demand, with choices: {choices}")
            return

        init_disable_level = yield from self.init_disable_level(
            choices=choices,
            float_result=float_result,
            demand=demand,
            zero_evaluation=zero_evaluation,
            layer_selector=layer_selector)

        yield from self.stand_high(
            choices=choices,
            float_result=float_result,
            demand=demand,
            init_disable_level=init_disable_level,
            layer_selector=layer_selector)

    def init_disable_level(self,
                           choices: Dict[str, object],
                           float_result: Dict[EvaluationDatasetType, float],
                           demand: Dict[EvaluationDatasetType, float],
                           zero_evaluation: Dict[EvaluationDatasetType, float],
                           layer_selector: LayerSelector,
                           ) -> Generator[Dict[str, object], None, int]:
        # searching for best disable level
        min_level = 0
        max_level = len(layer_selector.layer_groups)
        while min_level < max_level:
            mid = (min_level + max_level) // 2
            choices[self.name_of_disable_names] = layer_selector.select_layers_by_disable_level(mid)
            if mid > 0:
                self.logger.debug(f"Trying config: {choices}")
                evaluation = yield choices
            else:
                evaluation = zero_evaluation
            if is_demand_satisfied(demand, float_result, evaluation):
                max_level = mid
            else:
                min_level = mid + 1

        self.logger.info(f"Fundamental disable level: {min_level} with choices: {choices}")
        return min_level

    def permute(self,
                variable_names: List[str],
                choices: Dict[str, object],
                variables_current_position: Dict[str, int],
                variable_index: int = 0) -> Generator[Dict[str, object], None, None]:
        # if no variables, try once
        if variable_index >= len(variable_names) or variable_index < 0:
            yield choices
            return

        variable_name = variable_names[variable_index]
        variable_choices = self.variables_choices[variable_name]
        # permutation An
        if variable_index == len(variable_names) - 1:
            for i in range(len(variable_choices)):
                choices[variable_name] = variable_choices[variables_current_position[variable_name]]
                yield choices
                variables_current_position[variable_name] += 1
                variables_current_position[variable_name] %= len(variable_choices)
            return
        for i in range(len(variable_choices)):
            choices[variable_name] = variable_choices[variables_current_position[variable_name]]
            yield from self.permute(variable_names, choices, variables_current_position, variable_index + 1)
            variables_current_position[variable_name] += 1
            variables_current_position[variable_name] %= len(variable_choices)
        return

    def stand_high(self,
                   choices: Dict[str, object],
                   float_result: Dict[EvaluationDatasetType, float],
                   demand: Dict[EvaluationDatasetType, float],
                   init_disable_level: int,
                   layer_selector: LayerSelector) -> Generator[Dict[str, object], None, None]:
        # standing high
        variable_names = list(self.variables_choices.keys())
        reduce_level = 1
        best_choices = deepcopy(choices)
        current_disable_level = init_disable_level
        variables_current_position: Dict[str, int] = {
            variable_name: 0
            for variable_name in self.variables_choices}
        while current_disable_level - reduce_level >= 0:
            choices[self.name_of_disable_names] = layer_selector.select_layers_by_disable_level(
                current_disable_level - reduce_level)
            self.logger.info(f"Current disable level: {current_disable_level}, try to reduce: {reduce_level}")

            has_found_satisfied_config = False
            for trying in self.permute(variable_names, choices, variables_current_position):
                self.logger.debug(f"Trying config: {trying}")
                evaluation = yield trying
                if is_demand_satisfied(demand, float_result, evaluation):
                    has_found_satisfied_config = True
                    best_choices = deepcopy(trying)
                    break

            if not has_found_satisfied_config:
                if reduce_level == 1:
                    self.logger.info(
                        f"Failed to find satisfied config with less disable level, return best choices: {best_choices}")
                    yield best_choices
                    return
                else:
                    reduce_level = 1
                    self.logger.info(f"Reset reduce level to 1")
                    continue

            current_disable_level -= reduce_level
            reduce_level = max(min(reduce_level * 2, current_disable_level), 1)

        self.logger.info(f"No disable layer can satisfy demand, with choices: {choices}")
        return
