import torch.nn

from msmodelslim.pytorch.llm_ptq.accelerate_adapter import PrepareWeight


def once(func):
    is_executed = False

    def wrapper(*args, **kwargs):
        nonlocal is_executed
        if is_executed:
            return

        func(*args, **kwargs)
        is_executed = True
        return

    return wrapper


@once
def register_bias_func(model: torch.nn.Module):
    # mindie需要传浮点bias
    for _, module in model.named_modules():
        with PrepareWeight(module):
            if isinstance(module, torch.nn.Linear) and hasattr(module, 'bias') and module.bias is not None:
                module.origin_bias = module.bias.clone().cpu()


register_bias = register_bias_func
