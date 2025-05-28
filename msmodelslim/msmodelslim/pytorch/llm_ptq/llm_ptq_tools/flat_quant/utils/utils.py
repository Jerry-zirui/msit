import random
import numpy as np
import torch
try:
    import torch_npu
    npu_available = True
except:
    npu_available = False
import transformers


def seed_everything(seed=0) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    transformers.set_seed(seed)
    if npu_available:
        torch_npu.npu.manual_seed(seed)
        torch_npu.npu.manual_seed_all(seed)

def process_item(item, device):
    if isinstance(item, torch.Tensor):
        return item.to(device)
    elif isinstance(item, (list, tuple)):
        return type(item)([process_item(x, device) for x in item])
    elif isinstance(item, dict):
        return {k: process_item(v, device) for k, v in item.items()}
    else:
        return item

def to_device(data, device):
    device = torch.device(device)
    
    # 处理单个元素的情况
    if not isinstance(data, (list, tuple)):
        return process_item(data, device)
    
    # 处理列表或元组的情况
    prepared_data = []
    for batch in data:
        prepared_data.append(process_item(batch, device))
            
    # 保持和输入相同的类型
    return type(data)(prepared_data)
