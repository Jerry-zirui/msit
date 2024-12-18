from abc import ABC
from collections import namedtuple
from typing import List, Tuple, Dict

from msmodelslim import logger as msmodelslim_logger
from msmodelslim.pytorch.llm_ptq.config_selector.config_selector import LayerConfigDictSelector
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig

Range = Tuple[float, float]
LayerParam = Tuple[float, str]
LayerConfigDict = Dict[str, QuantConfig]

LayerContex = namedtuple('LayerContex', ['config', 'param'])
GlobalContex = namedtuple('GlobalContex', ['layers', 'threshold1', 'threshold2'])
RangeSelector = namedtuple('RangeSelector', ['min_value', 'max_value', 'selector'])


class MixLayerParamRangeSelector(LayerConfigDictSelector, ABC):

    def __init__(self):
        super().__init__()
        self.config_selectors: List[RangeSelector] = []

    def add_range_selector(self, min_value, max_value, selector):
        self.config_selectors.append(RangeSelector(min_value=min_value, max_value=max_value, selector=selector))

    def select(self, *args, **kwargs):
        layer_configs = kwargs.pop('layer_configs')
        layer_params = kwargs.pop('layer_params')
        for layer_param, name in layer_params:
            if name not in layer_configs:
                msmodelslim_logger.warning(f'skip {name} because it is not in layer config map')
                continue
            layer_config = layer_configs[name]
            for range_selector in self.config_selectors:
                if range_selector.min_value <= layer_param <= range_selector.max_value:
                    msmodelslim_logger.debug(
                        f'{name} will use selector {type(range_selector.selector)} because {range_selector.min_value} <= {layer_param} <= {range_selector.max_value}')
                    range_selector.selector.select(layer_config=layer_config, **kwargs)
