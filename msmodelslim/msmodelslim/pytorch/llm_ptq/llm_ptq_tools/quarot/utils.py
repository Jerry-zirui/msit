import logging
from datetime import datetime

import torch
import numpy as np

from accelerate import dispatch_model, infer_auto_device_map
from accelerate.utils import get_balanced_memory


supported_models = [
            'meta-llama/Llama-2-7b-hf',
            'meta-llama/Llama-2-13b-hf',
            'meta-llama/Llama-2-70b-hf',
            'meta-llama/Meta-Llama-3-8B',
            'meta-llama/Meta-Llama-3-70B',
            'facebook/opt-125m'
            ]
supported_datasets = ['wikitext2', 'ptb', 'c4']

# These flags disable using TensorFloat-32 tensor cores (to avoid numerical issues)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')


def llama_down_proj_groupsize(model, groupsize):
    if groupsize > 1:
        raise ValueError('groupsize should be greater than 1!')
    
    if model.config.intermediate_size % groupsize == 0:
        logging.info('(Act.) Groupsiz = Down_proj Groupsize: %s', groupsize)
        return groupsize

    group_num = int(model.config.hidden_size / groupsize)
    if not (groupsize * group_num == model.config.hidden_size):
        raise ValueError('Invalid groupsize for llama!')

    down_proj_groupsize = model.config.intermediate_size // group_num
    if not (down_proj_groupsize * group_num == model.config.intermediate_size):
        raise ValueError('Invalid groupsize for down_proj!')
    logging.info('(Act.) Groupsize: %s, Down_proj Groupsize: %s', groupsize, down_proj_groupsize)
    return down_proj_groupsize
