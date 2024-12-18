from abc import ABC

from msmodelslim.pytorch.llm_ptq.config_selector.config_selector import LayerConfigSelector
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import WeightQuantMethod, QuantType
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.config_utils import \
    check_and_generate_config_param


class W8A8SStaticKMeansSelector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        layer_name = kwargs.pop('layer_name')
        new_config = QuantConfig(w_bit=8,
                                 a_bit=8,
                                 w_method=WeightQuantMethod.KMeans,
                                 is_dynamic=False,
                                 lut_len=22 if 'lut_len' not in kwargs else kwargs['lut_len'])
        kwargs['layer_configs'][layer_name] = new_config
        assert new_config.model_quant_type == QuantType.W8A8S and new_config.w_method == WeightQuantMethod.KMeans


class W8A8Selector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        layer_name = kwargs.pop('layer_name')
        new_config = QuantConfig(w_bit=8,
                                 a_bit=8,
                                 is_dynamic=False)
        kwargs['layer_configs'][layer_name] = new_config
        assert new_config.model_quant_type == QuantType.W8A8


class FloatSelector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        layer_name = kwargs.pop('layer_name')
        new_config = QuantConfig(w_bit=16,
                                 a_bit=16)
        kwargs['layer_configs'][layer_name] = new_config
        assert new_config.model_quant_type == QuantType.FLOAT


class W4A8Selector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        layer_name = kwargs.pop('layer_name')
        new_config = QuantConfig(w_bit=4,
                                 a_bit=8)
        kwargs['layer_configs'][layer_name] = new_config
        assert new_config.model_quant_type == QuantType.W4A8
