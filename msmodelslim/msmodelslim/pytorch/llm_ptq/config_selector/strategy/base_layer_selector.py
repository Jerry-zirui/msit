from abc import ABC

from msmodelslim.pytorch.llm_ptq.config_selector.config_selector import LayerConfigSelector
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import WeightQuantMethod, QuantType
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.config_utils import \
    check_and_generate_config_param


class W8A8SStaticKMeansSelector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        config = kwargs.pop('layer_config')
        config.w_bits = 8
        config.a_bits = 8
        config.w_method = WeightQuantMethod.KMeans
        config.is_dynamic = False
        config.lut_len = 22 if 'lut_len' not in kwargs else kwargs['lut_len']
        check_and_generate_config_param(config)
        assert config.model_quant_type == QuantType.W8A8S and config.w_method == WeightQuantMethod.KMeans


class W8A8Selector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        config = kwargs.pop('layer_config')
        config.w_bits = 8
        config.a_bits = 8
        config.w_method = config.w_method if config.w_method != WeightQuantMethod.KMeans else WeightQuantMethod.MinMax
        config.is_dynamic = False
        check_and_generate_config_param(config)
        assert config.model_quant_type == QuantType.W8A8


class FloatSelector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        config = kwargs.pop('layer_config')
        config.w_bits = 16
        config.a_bits = 16
        check_and_generate_config_param(config)
        assert config.model_quant_type == QuantType.FLOAT


class W4A8Selector(LayerConfigSelector, ABC):

    def select(self, *args, **kwargs):
        config = kwargs.pop('layer_config')
        config.w_bits = 4
        config.a_bits = 8
        config.is_dynamic = False
        check_and_generate_config_param(config)
        assert config.model_quant_type == QuantType.W4A8
