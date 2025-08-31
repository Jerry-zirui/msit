import torch
import torch.nn as nn

import numpy as np


def quantize_L2(keep_mask, para, threshold: int=2, RTN: bool=True):
    para = para.to(dtype=torch.half)
    mant, exp = split_half(para)
    exp2fp8 = exp.clone()
    exp2fp8[:] = threshold
    sign = para.sign()
    mant = mant.abs()

    region2zero = exp < -14
    region2one = (exp > -15) & (exp < threshold - 10)

    quanted_mant = mant.clone()
    torch.ldexp(quanted_mant, exp2fp8, out=quanted_mant)
    if RTN:
        quanted_mant = quanted_mant.round().to(dtype=torch.half)
    else:
        quanted_mant = quanted_mant.trunc().to(dtype=torch.half)
    torch.ldexp(quanted_mant, -exp2fp8, out=quanted_mant)

    quanted_mant[region2zero] = 0.
    quanted_mant[keep_mask] = mant[keep_mask]
    quanted_mant[region2one] = 1.
    region2two = region2one & (mant > 1.5)
    quanted_mant[region2two] = 2.
    res = torch.ldexp(quanted_mant, exp).to(dtype=torch.half)
    res *= sign

    return res.to(dtype=torch.float16)


def quantize_clip(para, threshold: int = 2, RTN: bool = True):
    para = para.to(dtype=torch.half)
    mant, exp = split_half(para)
    exp2fp8 = exp.clone()
    exp2fp8[:] = threshold
    sign = para.sign()
    mant = mant.abs()

    region2zero = exp < -14
    region2one = (exp > -15) & (exp < threshold - 10)

    quanted_mant = mant.clone()
    torch.ldexp(quanted_mant, exp2fp8, out=quanted_mant)
    if RTN:
        quanted_mant = quanted_mant.round().to(dtype=torch.half)
    else:
        quanted_mant = quanted_mant.trunc().to(dtype=torch.half)
    torch.ldexp(quanted_mant, -exp2fp8, out=quanted_mant)

    quanted_mant[region2zero] = 0.
    quanted_mant[region2one] = 1.
    region2two = region2one & (mant > 1.5)
    quanted_mant[region2two] = 2.
    res = torch.ldexp(quanted_mant, exp).to(dtype=torch.half)
    res *= sign

    return res


def split_half(para, zero_exp_value=0):
    if isinstance(para, torch.Tensor):
        mant, exp = para.frexp()
    elif isinstance(para, np.ndarray):
        mant, exp = np.frexp(para)
    else:
        raise TypeError("input must be torch.Tensor or np.ndarray")

    region_inf = (para == np.half("inf")) | (para == np.half("-inf"))
    region_nan = para == np.half("Nan")
    zero_exp = para == 0
    exp = exp - 1
    exp[exp < -14] = -15  # subnormals
    exp[region_inf | region_nan] = 16  # inf and nan
    region_subnormal = (exp == -15)
    exp[zero_exp] = zero_exp_value
    mant = mant * 2
    mant[region_subnormal] = (para * 2**15)[region_subnormal]
    return mant, exp


class AdmmPruner:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.shape[0]
        self.columns = layer.weight.shape[1]
        self.XX = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
        self.scaler_row = torch.zeros((self.columns), device=self.dev)

    def add_batch(self, inp):
        X = inp.reshape(-1, inp.shape[-1]).float()
        self.XX += X.T.matmul(X)  # Hessain

        inp_tmp = inp.clone()
        if len(inp_tmp.shape) == 2:
            inp_tmp = inp_tmp.unsqueeze(0)
        tmp = inp_tmp.shape[0]
        if isinstance(self.layer, nn.Linear):
            if len(inp_tmp.shape) == 3:
                inp_tmp = inp_tmp.reshape((-1, inp_tmp.shape[-1]))
            inp_tmp = inp_tmp.t()
        
        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        inp_tmp = inp_tmp.type(torch.float32)
        self.scaler_row += torch.norm(inp_tmp, p=2, dim=1) ** 2 / self.nsamples
    
    @torch.no_grad()
    def fasterprune(
        self, 
        sparse_ratio, 
        keep_bits, 
        keep_proportion, 
        percdamp=0.1, 
        iterative_prune=15, 
        iters=20, 
    ):
        XX = self.XX
        norm = torch.diag(XX).sqrt() + 1e-8
        XX = XX / norm
        XX = (XX.T / norm).T
        W = (self.layer.weight.float().detach() * norm).T

        rho0 = percdamp * torch.diag(XX).mean()
        diag = torch.arange(XX.shape[0], device=XX.device)
        XX[diag, diag] += rho0
        
        rho = 1

        XY = XX.matmul(W)
        XX[diag, diag] += rho

        o_device = XX.device
        XX = XX.to("cpu")
        XXinv = torch.inverse(XX).to(o_device)
        self.XX = None
        del XX
        
        U = torch.zeros_like(W)

        for itt in range(iters):
            if iterative_prune > 0 and itt < iterative_prune:
                topk = torch.topk((W+U).abs().flatten(), k=int(W.numel() * sparse_ratio), largest=False)
                # topk will have .indices and .values
                mask = torch.ones(W.numel(), dtype=torch.bool, device=W.device)
                mask[topk.indices] = 0
                mask = mask.reshape(W.shape)
                del topk
            Z = (W + U) * mask

            U = U + (W - Z)

            W = XXinv.matmul(XY + rho*(Z-U))

        Z = (W + U) * mask
        out = (Z.T / norm)

        print((out == 0).sum().item() / out.numel())

        self.layer.weight.data = out.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype).contiguous()

        print("enter my quant")

        def get_keep_mask2(keep_proportion = 0.02):
            weights_fp8 = quantize_clip(para=self.layer.weight.data, threshold=keep_bits)
            keep_metric = torch.abs(self.layer.weight.data - weights_fp8) * torch.sqrt(self.scaler_row.reshape((1, -1)))
            value2keep = keep_metric.flatten().sort(descending=True)[0][int(keep_metric.numel() * keep_proportion-1)]
            region2keep = (keep_metric >= value2keep)
            return region2keep
        
        keep_mask = get_keep_mask2(keep_proportion=keep_proportion)
        self.layer.weight.data = quantize_L2(keep_mask=keep_mask, para=self.layer.weight.data, threshold=keep_bits)

    def free(self):
        self.XX = None
        torch.npu.empty_cache()
