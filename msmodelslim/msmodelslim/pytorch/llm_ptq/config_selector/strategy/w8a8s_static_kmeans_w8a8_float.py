import functools
from abc import ABC
from collections import namedtuple
from typing import Tuple, Dict, List

from ascend_utils.common.security import check_element_type
from msmodelslim.pytorch.llm_ptq.config_selector.config_selector import LayerConfigDictSelector, \
    LayerConfigSelector
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import WeightQuantMethod
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config import QuantConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.config_utils import \
    check_and_generate_config_param
from msmodelslim import logger as msmodelslim_logger

Range = Tuple[float, float]
LayerParam = Tuple[float, str]
LayerConfigDict = Dict[str, QuantConfig]

LayerContex = namedtuple('LayerContex', ['config', 'param'])
GlobalContex = namedtuple('GlobalContex', ['layers', 'threshold1', 'threshold2'])


class W8A8SStaticKMeansSelector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        config = kwargs.pop('layer_config')
        config.w_bits = 8
        config.a_bits = 8
        config.w_method = WeightQuantMethod.KMeans
        config.is_dynamic = False
        config.lut_len = 22 if 'lut_len' not in kwargs else kwargs['lut_len']
        check_and_generate_config_param(config)


class W8A8Selector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        config = kwargs.pop('layer_config')
        config.w_bits = 8
        config.a_bits = 8
        config.w_method = config.w_method if config.w_method != WeightQuantMethod.KMeans else WeightQuantMethod.MinMax
        config.is_dynamic = False
        check_and_generate_config_param(config)


class FloatSelector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        config = kwargs.pop('layer_config')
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
                    range_selector.selector.select(layer_config=layer_config)


class W8A8SStaticKMeansW8A8Float(MixLayerParamRangeSelector):
    """
    W8A8S-Static-KMeans/W8A8/Float三类型层间混精选择。
    """

    def setup(self, *args, **kwargs):
        """
        通过两个阈值进行W8-Lut/W8/Float三种类型的层间混精选择。
        -∞ <= layer_param <= threshold1:            QuantType.W8A8S with KMeans
        threshold1 <= layer_param <= threshold2:    QuantType.W8A8
        threshold2 <= layer_param <= +∞:            QuantType.FLOAT
        """

        threshold1 = kwargs.pop('threshold1')
        use_alpha = kwargs.pop('use_alpha') if 'use_alpha' in kwargs else False
        threshold2 = threshold1 * kwargs.pop('alpha') if use_alpha else kwargs.pop('threshold2')

        self.add_range_selector(min_value=float('-inf'), max_value=threshold1, selector=W8A8SStaticKMeansSelector())
        self.add_range_selector(min_value=threshold1, max_value=threshold2, selector=W8A8Selector())
        self.add_range_selector(min_value=threshold2, max_value=float('inf'), selector=FloatSelector())

    def match(self, *args, **kwargs) -> bool:
        if 'mix_types' not in kwargs:
            msmodelslim_logger.debug(f'Not match because mix_types is not specified')
            return False

        mix_types = kwargs.pop('mix_types')

        try:
            check_element_type(mix_types, str, list)
        except (ValueError, TypeError) as e:
            msmodelslim_logger.debug(f'Not match because {e}')
            return False

        target_mix_type_set = {'w8a8s_static_kmeans', 'w8a8', 'float'}

        if set(mix_types) != target_mix_type_set:
            msmodelslim_logger.debug(f'Not match because {set(mix_types)} != {target_mix_type_set}')
            return False

        msmodelslim_logger.info(f'Layer selector match {type(self)}')

        return True
