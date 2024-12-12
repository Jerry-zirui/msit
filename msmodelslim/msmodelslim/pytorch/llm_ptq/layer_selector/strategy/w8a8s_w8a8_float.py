import functools
from abc import ABC
from collections import namedtuple
from typing import Tuple, Dict, List

from msit.components.utils.security_check import check_element_type
from msmodelslim.pytorch.llm_ptq.layer_selector.layer_config_dict_selector import LayerConfigDictSelector, \
    LayerConfigSelector
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import WeightQuantMethod
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config import QuantConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.config_utils import \
    check_and_generate_config_param

Range = Tuple[float, float]
LayerParam = Tuple[float, str]
LayerConfigDict = Dict[str, QuantConfig]
LayerParmaContex = namedtuple('LayerParmaContex', ['layer_configs', 'layer_params', 'threshold1', 'threshold2'])


class W8A8SKMeansSelector(LayerConfigSelector, ABC):

    def select(self, config: QuantConfig):
        config.w_bits = 8
        config.a_bits = 8
        config.w_method = WeightQuantMethod.KMeans
        config.is_dynamic = False
        check_and_generate_config_param(config)


class W8A8Selector(LayerConfigSelector, ABC):

    def select(self, config: QuantConfig):
        config.w_bits = 8
        config.a_bits = 8
        config.w_method = config.w_method if config.w_method != WeightQuantMethod.KMeans else WeightQuantMethod.MinMax
        config.is_dynamic = False
        check_and_generate_config_param(config)


class FloatSelector(LayerConfigSelector, ABC):

    def select(self, config: QuantConfig):
        config.w_bits = 16
        config.a_bits = 16
        check_and_generate_config_param(config)


RangeSelector = namedtuple('RangeSelector', ['min_value', 'max_value', 'selector'])


class MixLayerParamRangeSelector(LayerConfigDictSelector, ABC):

    def __init__(self):
        super().__init__()
        self.config_selectors: List[RangeSelector] = []

    def add_range_selector(self, min_value, max_value, selector):
        self.config_selectors.append(RangeSelector(min_value=min_value, max_value=max_value, selector=selector))

    def select(self, contex: LayerParmaContex):
        for layer_param, name in contex.layer_params:
            for range_selector in self.config_selectors:
                if range_selector.min_value <= layer_param <= range_selector.max_value:
                    range_selector.selector.select(contex.layer_configs)


class W8A8SKMeansW8A8Float(MixLayerParamRangeSelector):
    """
    W8A8S-KMeans/W8A8/Float三类型层间混精选择。
    """

    def setup(self, contex):

        """
        通过两个阈值进行W8-Lut/W8/Float三种类型的层间混精选择。
        -∞ <= layer_param <= threshold1:            QuantType.W8A8S with KMeans
        threshold1 <= layer_param <= threshold2:    QuantType.W8A8
        threshold2 <= layer_param <= +∞:            QuantType.FLOAT
        """

        self.add_range_selector(min_value=float('-inf'), max_value=contex.threshold1, selector=W8A8SKMeansSelector())
        self.add_range_selector(min_value=contex.threshold1, max_value=contex.threshold2,
                                selector=W8A8SKMeansSelector())
        self.add_range_selector(min_value=contex.threshold2, max_value=float('inf'), selector=W8A8SKMeansSelector())

    def match(self, contex) -> bool:
        if not isinstance(contex, LayerParmaContex):
            return False

        try:
            check_element_type(contex.layer_params, element_type=LayerParam, value_type=list)
        except TypeError or ValueError:
            return False

        try:
            check_element_type(contex.layer_configs, element_type=QuantConfig, value_type=dict)
        except TypeError or ValueError:
            return False

        return True
