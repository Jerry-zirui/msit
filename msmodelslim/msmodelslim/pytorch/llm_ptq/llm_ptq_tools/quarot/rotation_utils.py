import math
import typing

import tqdm
import torch
import transformers

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quarot import model_utils
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quarot import utils
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quarot import quant_utils
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quarot.hadamard_utils import (
    random_hadamard_matrix, apply_exact_had_to_linear, is_pow2, get_hadK
)
from msmodelslim.pytorch.llm_ptq.anti_outlier.graph_utils import NormBias, PatternProcess
from msmodelslim.pytorch.llm_ptq.anti_outlier.dag_utils.torch_dag_adapter import TorchDAGAdapter


def quarot_rotate_weights(model: torch.nn.Module, dag_adapter: TorchDAGAdapter, fp32_had=True) -> None:
    norm_linear_subgraph = dag_adapter.get_norm_linear_subgraph()
    norm_linear_mapping = []
    for norm in norm_linear_subgraph:
        norm_module = PatternProcess.get_module_by_name(model, norm)
        linear_modules = []
        for linear in norm_linear_subgraph[norm]:
            linear_module = PatternProcess.get_module_by_name(model, linear)
            linear_modules.append(linear_module)
        norm_linear_mapping.append((norm_module, linear_modules))
    pre_head_norm, lm_head = dag_adapter.get_pre_head_norm_and_head_pair()
    pre_head_norm = PatternProcess.get_module_by_name(model, pre_head_norm)
    lm_head = PatternProcess.get_module_by_name(model, lm_head)
    norm_linear_mapping.append((pre_head_norm, [lm_head]))

    embeddings = model_utils.get_embeddings(model)
    norm_class = list(set([m.__class__ for m in model.modules() if "norm" in m.__class__.__name__.lower()]))[0]
    fuse_layer_norms(model, embeddings, norm_linear_mapping, norm_class)
    rotate_model(model)

    # Add Online Rotation Wrapper to the model
    output_layers, down_layers = dag_adapter.get_output_and_down_linear_layers()
    output_layers = [(linear, PatternProcess.get_module_by_name(model, linear)) for linear in output_layers]
    down_layers = [(linear, PatternProcess.get_module_by_name(model, linear)) for linear in down_layers]

    for name, module in output_layers + down_layers:
        wrapped = quant_utils.OnlineRotationWrapper(module)
        is_output_layer = name in [n for n, _ in output_layers]
        if is_output_layer:
            had_K, K = get_hadK(model.config.num_attention_heads)
            wrapped.online_partial_had = True
        else:
            had_K, K = get_hadK(model.config.intermediate_size)
            wrapped.online_full_had = True
        wrapped.had_K = had_K
        wrapped.K = K
        wrapped.had_dim = model.config.hidden_size // model.config.num_attention_heads
        wrapped.fp32_had = fp32_had

        levels = name.split(".")
        preceding_levels, lowest_level = levels[:-1], levels[-1]

        cur_mod = model
        for s in preceding_levels:
            cur_mod = getattr(cur_mod, s)
        setattr(cur_mod, lowest_level, wrapped)


def fuse_ln_linear(layernorm: torch.nn.Module, linear_layers: typing.Iterable[torch.nn.Linear]) -> None:
    """
    fuse the linear operations in Layernorm into the adjacent linear blocks.
    """
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype
        linear_device = linear.weight.device

        # Calculating new weight and bias
        W_ = linear.weight.data.to(device=utils.DEV, dtype=torch.float64)
        if isinstance(layernorm, NormBias):
            linear.weight.data = (W_ * layernorm.module.weight.to(device=utils.DEV, dtype=torch.float64))
        else:
            linear.weight.data = (W_ * layernorm.weight.to(device=utils.DEV, dtype=torch.float64))


        if hasattr(layernorm, 'bias'):
            # TODO 添加对NormBias的判断
            if linear.bias is None:
                linear.bias = torch.nn.Parameter(torch.zeros(linear.out_features, dtype=torch.float64))
            # TODO anti之后的linear有bias且bias在cpu上
            linear.bias.data = linear.bias.data.to(device=utils.DEV, dtype=torch.float64) + torch.matmul(W_, layernorm.bias.to(device=utils.DEV, dtype=torch.float64))
            linear.bias.data = linear.bias.data.to(device=linear_device, dtype=linear_dtype)
        
        linear.weight.data = linear.weight.data.to(device=linear_device, dtype=linear_dtype)
        del W_
        torch.npu.empty_cache()


def bake_mean_into_linear(linear: torch.nn.Linear) -> None:
    """
    This function takes a linear layer and subtracts the means from the
    weights and biases. This will result in the linear layer performing
    the mean substitution which is usually done inside layernorm.
    """
    linear_dtype = linear.weight.dtype
    W_ = linear.weight.data.double()
    linear.weight.data = W_ - W_.mean(dim=-2, keepdim=True)
    linear.weight.data = linear.weight.data.to(linear_dtype)
    if linear.bias is not None:
        b_ = linear.bias.data.double()
        linear.bias.data = b_ - b_.mean()
        linear.bias.data = linear.bias.data.to(linear_dtype)


def fuse_layer_norms(
        model: torch.nn.Module,
        embeddings: typing.List[torch.nn.Module],
        norm_linear_mapping: typing.Iterable,
        norm_type: torch.nn.Module
):
    # Embedding fusion
    for W in embeddings:
        dtype = W.weight.dtype
        device = W.weight.device
        W_ = W.weight.data.to(device=device, dtype=torch.float32)
        W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(device=device, dtype=dtype)

    # Fuse the linear operations in Layernorm into the adjacent linear blocks.
    for norm_module, linear_modules in norm_linear_mapping:
        fuse_ln_linear(norm_module, linear_modules)

    # After fusing the weights into linear layers, replace the norm class with customized norm class
    model_utils.replace_modules(
        model,
        norm_type,
        lambda module: model_utils.RMSN(model.config.hidden_size, module.weight.device, dtype=model.dtype),
        replace_layers=False,
    )
    

def random_orthogonal_matrix(size, device):
    """
    Generate a random orthogonal matrix of the specified size.
    First, we generate a random matrix with entries from a standard distribution.
    Then, we use QR decomposition to obtain an orthogonal matrix.
    Finally, we multiply by a diagonal matrix with diag r to adjust the signs.

    Args:
    size (int): The size of the matrix (size x size).

    Returns:
    torch.Tensor: An orthogonal matrix of the specified size.
    """
    torch.cuda.empty_cache()
    random_matrix = torch.randn(size, size, dtype=torch.float64).to(device)
    q, r = torch.linalg.qr(random_matrix)
    q *= torch.sign(torch.diag(r)).unsqueeze(0)
    return q


def get_orthogonal_matrix(size, mode, device=utils.DEV):
    if mode == 'random':
        return random_orthogonal_matrix(size, device)
    elif mode == 'hadamard':
        return random_hadamard_matrix(size, device)
    else:
        raise ValueError(f'Unknown mode {mode}')


def rotate_embeddings(model, Q: torch.Tensor) -> None:
    # Rotate the embeddings.
    model_type = model_utils.model_type_extractor(model)
    for W in model_utils.get_embeddings(model, model_type):
        dtype = W.weight.data.dtype
        device = W.weight.data.device
        W_ = W.weight.data.to(device=torch.device(utils.DEV), dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device=device, dtype=dtype)
        
        del W_
        torch.npu.empty_cache()


def rotate_attention_inputs(layer, Q, model_type) -> None:
    # Rotate the WQ, WK and WV matrices of the self-attention layer.
    if model_type == model_utils.BAICHUAN_MODEL:
        W = layer.self_attn.W_pack
        dtype = W.weight.dtype
        device = W.weight.device
        W_ = W.weight.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(dtype=dtype).to(device)
    else:
        for W in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]:
            dtype = W.weight.dtype
            device = W.weight.device
            W_ = W.weight.to(device=utils.DEV, dtype=torch.float64)
            W.weight.data = torch.matmul(W_, Q).to(dtype=dtype).to(device)


def rotate_attention_output(layer, Q, model_type) -> None:
    # Rotate output matrix of the self-attention layer.
    if model_type == model_utils.LLAMA_MODEL or model_type == model_utils.BAICHUAN_MODEL:
        W = layer.self_attn.o_proj
    elif model_type == model_utils.OPT_MODEL:
        W = layer.self_attn.out_proj
    else:
        raise ValueError(f'Unknown model type {model_type}')

    dtype = W.weight.data.dtype
    device = W.weight.device
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(dtype=dtype, device=device)
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(dtype=dtype, device=device)

def rotate_mlp_input(layer, Q, model_type):
    # Rotate the MLP input weights.
    if model_type == model_utils.LLAMA_MODEL or model_type == model_utils.BAICHUAN_MODEL:
        mlp_inputs = [layer.mlp.up_proj, layer.mlp.gate_proj]
    elif model_type == model_utils.OPT_MODEL:
        mlp_inputs = [layer.fc1]
    else:
        raise ValueError(f'Unknown model type {model_type}')
    for W in mlp_inputs:
        dtype = W.weight.dtype
        device = W.weight.device
        W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(dtype=dtype).to(device)


def rotate_mlp_output(layer, Q, model_type):
    # Rotate the MLP output weights and bias.
    if model_type == model_utils.LLAMA_MODEL or model_utils.BAICHUAN_MODEL:
        W = layer.mlp.down_proj
    elif model_type == model_utils.OPT_MODEL:
        W = layer.fc2
    else:
        raise ValueError(f'Unknown model type {model_type}')
    dtype = W.weight.data.dtype
    device = W.weight.data.device
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(dtype=dtype).to(device)
    # apply_exact_had_to_linear(W, had_dim=-1, output=False)  # apply exact (inverse) hadamard on the weights of mlp output
    from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quarot.hadamard_utils import apply_exact_had_to_output_weight
    apply_exact_had_to_output_weight(W, had_dim=-1, output=False)
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(dtype=dtype).to(device)


"""
def matmul_hadU_cuda_had(X, hadK, transpose=False):
    '''
    Apply hadamard transformation. 
    It reshapes X and applies Walsh-Hadamard transform to the last dimension. 
    Then, it will multiply the retult by another hadamard matrix.
    '''
    from fast_hadamard_transform import hadamard_transform
    from hadamard_utils import get_had172
    n = X.shape[-1]
    K = hadK.shape[-1]

    if transpose:
        hadK = hadK.T.contiguous()
    input = X.float().cuda().view(-1, K, n // K)
    input = hadamard_transform(input.contiguous(), scale=1 / math.sqrt(n))
    input = hadK.to(input.device).to(input.dtype) @ input
    return input.to(X.device).to(X.dtype).reshape(
        X.shape)
"""


def rotate_faster_down_proj(layer, model_type, hardK):
    from fast_hadamard_transform import hadamard_transform
    if model_type == model_utils.LLAMA_MODEL:
        W = layer.mlp.down_proj
    else:
        raise ValueError(f'Faster MLP is onlu supported for LLaMa models!')

    dtype = W.weight.data.dtype
    W.weight.data = matmul_hadU_cuda_had(W.weight.data.float().cuda(), hardK)
    W.weight.data = W.weight.data.to(dtype=dtype)


def rotate_head(model, Q: torch.Tensor) -> None:
    # Rotate the head.
    W = model_utils.get_lm_head(model, model_type=model_utils.model_type_extractor(model))
    dtype = W.weight.data.dtype
    device = W.weight.data.device
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(W_, Q).to(device=device, dtype=dtype)


def rotate_ov_proj(layer, model_type, head_num, head_dim):
    from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quarot.hadamard_utils import apply_exact_had_to_output_weight
    if model_type == model_utils.BAICHUAN_MODEL:
        W_pack = layer.self_attn.W_pack
        apply_exact_had_to_linear(W_pack, had_dim=head_dim, output=True, pack=True)
        # apply_exact_had_to_output_weight(W_pack, had_dim=-1, output=False, pack=True)
    else:
        v_proj = layer.self_attn.v_proj
        apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
    
    if model_type == model_utils.LLAMA_MODEL or model_type == model_utils.BAICHUAN_MODEL:
        o_proj = layer.self_attn.o_proj
    elif model_type == model_utils.OPT_MODEL:
        o_proj = layer.self_attn.out_proj
    else:
        raise ValueError(f'Unknown model type {model_type}')
    # apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)
    apply_exact_had_to_output_weight(o_proj, had_dim=-1, output=False)

# @torch.inference_mode()
def rotate_model(model):
    Q = get_orthogonal_matrix(model.config.hidden_size, "hadamard", utils.DEV)
    config = model.config
    num_heads = config.num_attention_heads
    model_dim = config.hidden_size
    head_dim = model_dim // num_heads

    model_type = model_utils.model_type_extractor(model)
    rotate_embeddings(model, Q)
    rotate_head(model, Q)
    utils.cleanup_memory()
    
    layers = model_utils.get_transformer_layers(model,
                                                model_type=model_type)
    for idx, layer in enumerate(tqdm.tqdm(layers, unit="layer", desc="Rotating")):
        rotate_attention_inputs(layers[idx], Q, model_type)
        rotate_attention_output(layers[idx], Q, model_type)
        rotate_mlp_input(layers[idx], Q, model_type)
        rotate_mlp_output(layers[idx], Q, model_type)
        rotate_ov_proj(layers[idx], model_type, num_heads, head_dim)
    


# @torch.inference_mode
def online_rotate(module, inp):
    x = torch.nn.functional.linear(inp[0], module.Q)
    return (x,) + inp[1:]


def register_online_rotation(module, Q: torch.Tensor):
    assert not hasattr(module, 'Q')
    module.register_buffer('Q', Q.T.to(module.weight.data))  # Note F.linear(x, A) performs x@A.T

    # We use forward_pre_hook because we capture the input using forward_hook, which could then capture the rotated input.
    # If we implement in the forward() the un-rotated original input will be captured.
    module.rotate_handle = module.register_forward_pre_hook(online_rotate)


class QKRotationWrapper(torch.nn.Module):

    def __init__(self, func, config, *args, **kwargs):
        super().__init__()
        self.config = config
        num_heads = config.num_attention_heads
        model_dim = config.hidden_size
        head_dim = model_dim // num_heads
        assert is_pow2(head_dim), f'Only power of 2 head_dim is supported for K-cache Quantization!'
        self.func = func
        self.k_quantizer = quant_utils.ActQuantizer()
        self.k_bits = 16
        if kwargs is not None:
            assert kwargs['k_groupsize'] in [-1,
                                             head_dim], f'Only token-wise/{head_dim}g quantization is supported for K-cache'
            self.k_bits = kwargs['k_bits']
            self.k_groupsize = kwargs['k_groupsize']
            self.k_sym = kwargs['k_sym']
            self.k_clip_ratio = kwargs['k_clip_ratio']
            self.k_quantizer.configure(bits=self.k_bits, groupsize=-1,
                                       # we put -1 to be toke-wise quantization and handle head-wise quantization by ourself
                                       sym=self.k_sym, clip_ratio=self.k_clip_ratio)

    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        q = hadamard_transform(q.float(), scale=1 / math.sqrt(q.shape[-1])).to(dtype)
        k = hadamard_transform(k.float(), scale=1 / math.sqrt(k.shape[-1])).to(dtype)
        (bsz, num_heads, seq_len, head_dim) = k.shape

        if self.k_groupsize == -1:  # token-wise quantization
            token_wise_k = k.transpose(1, 2).reshape(-1, self.config.hidden_size)
            self.k_quantizer.find_params(token_wise_k)
            k = self.k_quantizer(token_wise_k).reshape((bsz, seq_len, num_heads, head_dim)).transpose(1, 2).to(q)
        else:  # head-wise quantization
            per_head_k = k.view(-1, head_dim)
            self.k_quantizer.find_params(per_head_k)
            k = self.k_quantizer(per_head_k).reshape((bsz, num_heads, seq_len, head_dim)).to(q)

        self.k_quantizer.free()

        return q, k


def add_qk_rotation_wrapper_after_function_call_in_forward(module, function_name, *args, **kwargs):
    '''
    This function adds a rotation wrapper after the output of a function call in forward. 
    Only calls directly in the forward function are affected. calls by other functions called in forward are not affected.
    '''
    import monkeypatch
    import functools
    attr_name = f"{function_name}_qk_rotation_wrapper"
    assert not hasattr(module, attr_name)
    wrapper = monkeypatch.add_wrapper_after_function_call_in_method(module, "forward",
                                                                    function_name,
                                                                    functools.partial(QKRotationWrapper, *args,
                                                                                      **kwargs))
    setattr(module, attr_name, wrapper)


