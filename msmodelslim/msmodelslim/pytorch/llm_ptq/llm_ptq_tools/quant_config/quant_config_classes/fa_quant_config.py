#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes import BaseConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.config_utils import \
    check_and_generate_config_param
from ascend_utils.common.security import check_type

SUPPORT_TP_SIZES = [1, 2, 4, 8, 16]


class FAQuantConfig(BaseConfig):
    """
    FlashAttention Quantization的Config
    """

    def __init__(self,
                 last_config: BaseConfig,
                 use_fa_quant: bool = True,
                 fa_tp_size: int = 1,
                 fa_amp: int = 0
                 ):
        super().__init__()
        # 获取上一个config的所有属性，利用上一个config实例完成初始化，并进行参数的修改
        self._init_attribute_by_config(last_config)

        # 更新当前特有的属性
        self.use_fa_quant = use_fa_quant
        self.fa_tp_size = fa_tp_size
        self.fa_amp = fa_amp

        # 校验参数
        check_type(use_fa_quant, bool, param_name='use_fa_quant')
        if fa_tp_size not in SUPPORT_TP_SIZES:
            raise ValueError(f'fa_tp_size should be in f{SUPPORT_TP_SIZES}, but got {fa_tp_size}.')
        check_type(fa_amp, int, param_name='fa_amp')

        check_and_generate_config_param(self)
    