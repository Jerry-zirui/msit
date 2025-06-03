__all__ = ['get_trainable_parameters',
           'FlatQuantQuantizerConfig',
           'quantize_model']


from .flat_quant import (   
    get_trainable_parameters,
    FlatQuantQuantizerConfig,
    quantize_model
)

