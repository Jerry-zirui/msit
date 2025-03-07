from torch.nn import Linear

from msmodelslim.pytorch.lowbit.quant_modules import LinearQuantizer as LowBitLinearQuantizer

from .llm_ptq_tools.quant_modules import LinearQuantizer, LinearNf4Quantizer
from .utils import attention_mask_context, register_padding_filter, patch_padding_filter

register_padding_filter(Linear)
register_padding_filter(LinearQuantizer)
register_padding_filter(LinearNf4Quantizer)
register_padding_filter(LowBitLinearQuantizer)
