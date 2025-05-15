import re

from ascend_utils.common.security import get_valid_read_path
from msmodelslim.utils.practice_database import PracticeDatabase, ConfigTask, CustomizedParams

supported_quant_types = ["w4a16", "w4a8", "w8a16", "w8a8", "w8a8s", "w8a8c8"]


def check_label(label, w_bit, a_bit, use_kv_cache, is_sparse):
    """Check if the label matches the quantization parameters"""
    if label.get('w_bit') == w_bit and label.get('a_bit') == a_bit:
        if is_sparse and not label.get('is_sparse'):
            return False
        if use_kv_cache and not label.get('kv_cache'):
            return False
        return True
    return False




def confirm_to_continue( prompt: str = "Warning:  No configuration found.",
    error_msg: str = "The corresponding configuration is not currently supported",
    ):
    user_input = input(prompt+" Default configuration will be used. (Enter y to continue, otherwise it will exit): ").strip().lower()
    if user_input != 'y':
        raise ValueError(error_msg)
    return

           
class NaiveQuantization:
    def __init__(self, practice_entity: PracticeDatabase):
        self.naive_quantization_lab = practice_entity
        self.default_config_path = "../practice_lab/Default/default.yaml"
    def get_best_practice(self,
                          model_type: str,
                          **kwargs) -> ConfigTask:
        model_type_belong = re.match(r'^[a-zA-Z]+', model_type)
        if model_type_belong is None:
            raise ValueError(f"Invalid model_type: {model_type}.")

        # Handle explicit config path
        if 'config_path' in kwargs and kwargs['config_path'] is not None:
            config_path = get_valid_read_path(kwargs['config_path'], extensions=['yaml', 'yml'])
            config = self.naive_quantization_lab.get_task_by_path(config_path)
            if config is None:
                 confirm_to_continue(error_msg=f"Configuration not found at {config_path}")
                 config = self.naive_quantization_lab.get_task_by_path(self.default_config_path)
            return self.add_customized_config(config, **kwargs)

        # Handle quant_type matching
        quant_type = kwargs.get('quant_type', None)
        if quant_type:
            if quant_type in supported_quant_types:
                # Parse quant_type parameters
                match_result = re.match(r'^w(\d+)a(\d+)(c?8?)(s?)$', quant_type)
                if not match_result:
                    raise ValueError(f"Invalid quant_type format: {quant_type}")
                w_bit = int(match_result.group(1))
                a_bit = int(match_result.group(2))
                use_kv_cache = bool(match_result.group(3))
                is_sparse = bool(match_result.group(4))
            else:
                config = confirm_to_continue(error_msg=f"Unsupported quant_type: {quant_type}. Supported types: {supported_quant_types}")
                config = self.naive_quantization_lab.get_task_by_path(self.default_config_path)

        for config in self.naive_quantization_lab.iter_task(model_type_belong.group()):
            if quant_type:
                if model_type not in config.metadata.verified_model_types:
                    continue
                config_quant_type = config.metadata.label
                if not check_label(config_quant_type, w_bit, a_bit, use_kv_cache, is_sparse):
                    continue

            return self.add_customized_config(config, **kwargs)
        raise ValueError(f"No matching configuration found for model_type={model_type}")

    def add_customized_config(self, config: ConfigTask, **kwargs) -> ConfigTask:
        """Modify the config based on kwargs"""
        if config.customized_config is None:
            config.customized_config = CustomizedParams()

        for key, value in kwargs.items():
            if hasattr(config.customized_config, key):
                setattr(config.customized_config, key, value)
        return config
