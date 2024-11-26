import os
import math
import scipy
import torch
import numpy as np
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quarot import utils


cur_dir = os.path.dirname(os.path.abspath(__file__))
binary_file_path = os.path.join(cur_dir, "hadamard_matrice.npy")
HADAMARD_MATRICES = np.load(binary_file_path, allow_pickle=True).item()


# Adapted from https://github.com/Cornell-RelaxML/quip-sharp/blob/main/lib/utils/matmul_had.py

def get_hadk(n, transpose=False):
    hadk, k = None, None
    if n % 428 == 0:
        if not is_pow2(n // 428):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 428
        hadk = HADAMARD_MATRICES.get('get_had428')
    elif n % 172 == 0:  # llama-2-7b up
        if not is_pow2(n // 172):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 172
        hadk = HADAMARD_MATRICES.get('get_had172')
    elif n % 160 == 0:
        if not is_pow2(n // 160):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 160
        hadk = HADAMARD_MATRICES.get('get_had160')
    elif n % 156 == 0:  # llama-1-30b 3x hidden
        if not is_pow2(n // 156):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 156
        hadk = HADAMARD_MATRICES.get('get_had156')
    elif n % 140 == 0:  # llama-1-30b intermediate
        if not is_pow2(n // 140):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 140
        hadk = HADAMARD_MATRICES.get('get_had140')
    elif n % 112 == 0:
        if not is_pow2(n // 112):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 112
        hadk = HADAMARD_MATRICES.get('get_had112')
    elif n % 108 == 0:  # llama-1-13b intermediate
        if not is_pow2(n // 108):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 108
        hadk = HADAMARD_MATRICES.get('get_had108')
    elif n % 60 == 0:  # llama-1-13b 3x hidden
        if not is_pow2(n // 60):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 60
        hadk = HADAMARD_MATRICES.get('get_had60')
    elif n % 52 == 0:  # llama-1-13b 1x hidden
        if not is_pow2(n // 52):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 52
        hadk = HADAMARD_MATRICES.get('get_had52')
    elif n % 36 == 0:
        if not is_pow2(n // 36):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 36
        hadk = HADAMARD_MATRICES.get('get_had36')
    elif n % 28 == 0:  # llama-3 up
        if not is_pow2(n // 28):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 28
        hadk = HADAMARD_MATRICES.get('get_had28')
    elif n % 40 == 0:
        if not is_pow2(n // 40):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 40
        hadk = HADAMARD_MATRICES.get('get_had40')
    elif n % 20 == 0:
        if not is_pow2(n // 20):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 20
        hadk = HADAMARD_MATRICES.get('get_had20')
    elif n % 12 == 0:
        if not is_pow2(n // 12):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 12
        hadk = HADAMARD_MATRICES.get('get_had12')
    else:
        if not is_pow2(n):
            raise ValueError(f"{n}-order hadamard matrix construct failed")
        k = 1
    if hadk is not None and transpose:
        hadk = hadk.T

    return hadk, k


def hadamard_transform(x, scale, transpose=False):
    n = x.shape[-1]
    hadk, k = get_hadk(n, transpose)
    shape = x.shape
    x = x.clone().contiguous().view(-1, n, 1)
    output = x.clone()
    while x.shape[1] > k:
        x = x.view(x.shape[0], x.shape[1] // 2, 2, x.shape[2])
        output = output.view(x.shape)
        output[:, :, 0, :] = x[:, :, 0, :] + x[:, :, 1, :]
        output[:, :, 1, :] = x[:, :, 0, :] - x[:, :, 1, :]
        output = output.view(x.shape[0], x.shape[1], -1)
        (x, output) = (output, x)
    del output
    return x.view(shape) * scale


def matmul_had(x, transpose=False):
    n = x.shape[-1]
    shape = x.shape
    hadk, k = get_hadk(n, transpose)
    x = x.clone().view(-1, n, 1)
    output = x.clone()
    while x.shape[1] > k:
        x = x.view(x.shape[0], x.shape[1] // 2, 2, x.shape[2])
        output = output.view(x.shape)
        output[:, :, 0, :] = x[:, :, 0, :] + x[:, :, 1, :]
        output[:, :, 1, :] = x[:, :, 0, :] - x[:, :, 1, :]
        output = output.view(x.shape[0], x.shape[1], -1)
        (x, output) = (output, x)
    del output

    if k > 1:
        # Do not explicitly repeat - OOM
        # x = torch.bmm(
        #     hadk.repeat(len(x), 1, 1).to(x.device).to(x.dtype), x)
        # Use bcast instead
        x = hadk.view(1, k, k).to(x) @ x

    return x.view(shape) / torch.tensor(n).sqrt()


def matmul_had_t(x):
    return matmul_had(x, transpose=True)


def random_hadamard_matrix(size, device):
    # See https://cornell-relaxml.github.io/quip-sharp/ , Section "Randomized Hadamard Transformation"
    utils.set_seed(size)
    Q = torch.randint(low=0, high=2, size=(size,)).to(torch.float32)
    Q = Q * 2 - 1
    Q = torch.diag(Q)
    # Q = torch.eye(size).to(torch.float32)
    return matmul_had(Q).to(device)


def apply_exact_had_to_linear(module, had_dim=-1, output=False, pack=False):
    if not isinstance(module, torch.nn.Linear):
        raise TypeError
    in_features, out_features = module.in_features, module.out_features

    if had_dim != -1 and not is_pow2(had_dim):
        raise ValueError("Hadamard dimension must be a power of 2!")

    weight = module.weight.data
    dtype = weight.dtype
    device = weight.device
    init_shape = weight.shape
    weight = weight.to(device=utils.DEV, dtype=torch.float64)
    if pack:
        qkv = torch.split(weight, weight.shape[0] // 3, dim=0)
        weight = qkv[-1]

    if had_dim == -1:
        if output:
            weight = matmul_had(weight.t()).t()
        if not output:
            weight = matmul_had(weight, transpose=True)
    else:
        # Apply Hadamard to the last had_dim chunks of the weights
        if output:
            weight = weight.t()
            transposed_shape = weight.shape
            weight = hadamard_transform(
                weight.reshape(-1, transposed_shape[-1] // had_dim, had_dim),
                scale=1 / math.sqrt(had_dim)
            ).reshape(transposed_shape).t()
        else:
            raise NotImplementedError("Not implemented (or tested) yet!")
    if pack:
        q, k = qkv[0], qkv[1]
        weight = torch.cat([q, k, weight], dim=0)
    module.weight.data = weight.to(device=device, dtype=dtype)


def apply_exact_had_to_output_weight(module, had_dim=-1, output=False, pack=False):
    if not isinstance(module, torch.nn.Linear):
        raise TypeError
    in_features, out_features = module.in_features, module.out_features

    if had_dim != -1 and not is_pow2(had_dim):
        raise ValueError("Hadamard dimension must be a power of 2!")

    weight = module.weight.data
    dtype = weight.dtype
    device = weight.device
    init_shape = weight.shape
    weight = weight.to(device=utils.DEV, dtype=torch.float64)
    if pack:
        qkv = torch.split(weight, weight.shape[0] // 3, dim=0)
        weight = qkv[-1]

    if had_dim == -1:
        if output:
            weight = matmul_had(weight.t()).t()
        if not output:
            if in_features == 5120:
                H_128 = torch.Tensor(scipy.linalg.hadamard(128)).cpu().double()
                I_40 = torch.eye(40).cpu().double()
                H_40 = get_had40().cpu().double()
                I_128 = torch.eye(128).cpu().double()
                H_5120 = (torch.kron(I_40, H_128) @ torch.kron(H_40, I_128)) / math.sqrt(5120)
                weight = (H_5120 @ weight.t()).t()
            else:
                had_k, k = get_hadk(in_features)
                if had_k is None:
                    H = torch.Tensor(scipy.linalg.hadamard(in_features // k)).double() / math.sqrt(in_features)
                else:
                    H_2n = torch.Tensor(scipy.linalg.hadamard(in_features // k))
                    I_K = torch.eye(k).cpu().double()
                    H_K = had_k
                    I_2n = torch.eye(in_features // k).cpu().double()
                    H = (torch.kron(I_K, H_2n) @ torch.kron(H_K, I_2n)) / math.sqrt(in_features)
                weight = (H @ weight.t()).t()

    else:
        # Apply Hadamard to the last had_dim chunks of the weights
        if output:
            weight = weight.t()
            transposed_shape = weight.shape
            weight = hadamard_transform(
                weight.reshape(-1, transposed_shape[-1] // had_dim, had_dim),
                scale=1 / math.sqrt(had_dim)
            ).reshape(transposed_shape).t()
        else:
            raise NotImplementedError("Not implemented (or tested) yet!")

    if pack:
        q, k = qkv[0], qkv[1]
        weight = torch.cat([q, k, weight], dim=0)
    module.weight.data = weight.to(device=device, dtype=dtype)


def is_pow2(n):
    return (n & (n - 1) == 0) and (n > 0)
