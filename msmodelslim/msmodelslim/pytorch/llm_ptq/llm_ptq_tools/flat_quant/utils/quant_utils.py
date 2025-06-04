import torch

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_funcs import StatMinMaxObserver, linear_quantization_params


def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x


def get_qmin_qmax(bits, sym):
    if sym:
        q_max = torch.tensor(2 ** (bits - 1) - 1)
        q_min = -q_max -1
    else:
        q_max, q_min = torch.tensor(2 ** bits - 1), 0
    return q_max, q_min


def get_maxq(bits, sym):
    if sym:
        return torch.tensor(2 ** (bits - 1) - 1)
    else:
        return torch.tensor(2 ** bits - 1)


def sym_quant(x, scale, bits, round_value=None, is_signed=True):
    scale = scale.to(x.device)
    if is_signed:
        q_min, q_max = - 2 ** (bits - 1), 2 ** (bits - 1) - 1
    else:
        q_min, q_max = 0, 2 ** bits - 1
    if round_value is None:
        q = torch.clamp(round_ste(x / scale), q_min, q_max)
    else:
        q = torch.clamp(round_ste(x / scale + round_value), q_min, q_max)
    return q, scale


def sym_dequant(q, scale):
    return scale * q


def sym_quant_dequant(x, scale, bits, round_value=None, is_signed=True):
    return sym_dequant(*sym_quant(x, scale, bits, round_value, is_signed))


def asym_quant(x, scale, zero, bits, round_value=None, is_signed=True):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    if is_signed:
        q_min, q_max = - 2 ** (bits - 1), 2 ** (bits - 1) - 1
    else:
        q_min, q_max = 0, 2 ** bits - 1
    if round_value is None:
        q = torch.clamp(round_ste(x / scale) + zero, q_min, q_max)
    else:
        q = torch.clamp(round_ste(x / scale + round_value) + zero, q_min, q_max)
    return q, scale, zero


def asym_dequant(q, scale, zero):
    return scale * (q - zero)


def asym_quant_dequant(x, scale, zero, bits, round_value=None, is_signed=True):
    return asym_dequant(*asym_quant(x, scale, zero, bits, round_value, is_signed))


class ActivationQuantizer(torch.nn.Module):
    '''
        A class for quantizing the activations. We only support (both sym. and asym.) per-token quantization
        for the activations.
    '''
    def __init__(self, bits, sym=False, lac=False, groupsize=-1, clip_ratio=None, per_tensor=False, is_signed=True):
        super(ActivationQuantizer, self).__init__()
        self.bits = bits
        self.q_max, self.q_min = get_qmin_qmax(bits, sym)
        self.sym = sym
        self.lac = lac
        self._clip_ratio = clip_ratio
        self.groupsize = groupsize
        if self.groupsize > 0:
            raise NotImplementedError("Not support per-group quantization for activation yet.")
        if self.lac:
            init_value = 4.
            self.sigmoid = torch.nn.Sigmoid()
            self.clip_factor = torch.nn.Parameter(torch.ones((1, ))*init_value, requires_grad=True)
            # self.clip_factor_a_max = torch.nn.Parameter(torch.ones((1, ))*init_value, requires_grad=True)
            # self.clip_factor_a_min = torch.nn.Parameter(torch.ones((1, ))*init_value, requires_grad=True)
        
        self.enable = True
        self.per_tensor = per_tensor
        if per_tensor:
            self.observer = StatMinMaxObserver(
                bits,
                sym,
                True,
            )
        self.is_signed = is_signed
        self.scale, self.zero = None, None

    def reparameterize(self):
        if self.lac:
            # clip_factor_a_max = self.clip_factor_a_max
            # clip_factor_a_min = self.clip_factor_a_min
            # del self.clip_factor_a_max
            # del self.clip_factor_a_min
            # self.register_buffer('clip_factor_a_max', clip_factor_a_max)
            # self.register_buffer('clip_factor_a_min', clip_factor_a_min)
            clip_factor = self.clip_factor
            del self.clip_factor
            self.register_buffer('clip_factor', clip_factor)

    def __repr__(self):
        res = f"{self.__class__.__name__}(bits={self.bits}, sym={self.sym}, lac={self.lac}, per_tensor={self.per_tensor}, is_signed={self.is_signed})"
        return res

    def forward(self, x, quantize=True):
        if self.bits == 16 or (not self.enable):
            return x
        if not quantize:
            if self.per_tensor:
                self.observer.update(x)
            return x
        fq_x = self.fake_quant(x)
        return fq_x

    def fake_quant(self, x):
        x_dtype = x.dtype
        scale, zero = self.get_scale_zero(x)
        if self.sym:
            return sym_quant_dequant(x, scale, self.bits, is_signed=self.is_signed).to(x_dtype)
        else:
            return asym_quant_dequant(x, scale, zero, self.bits, is_signed=self.is_signed).to(x_dtype)  # TODO

    def get_clip_ratio(self):
        if self.lac:
            return self.sigmoid(self.clip_factor)
        else:
            return self._clip_ratio

    def get_scale_zero(self, x):
        if self.per_tensor:
            if self.scale is None or self.zero is None:
                if x is None:
                    x_min, x_max = self.observer.get_min_max("cpu")
                else:
                    x_min, x_max = self.observer.get_min_max(x.device)
                self.scale, self.zero = linear_quantization_params(
                    bit=self.bits,
                    x_min=x_min,
                    x_max=x_max,
                    q_signed=self.is_signed,
                    sym=self.sym
                )
            return self.scale, self.zero
        
        q_max = self.q_max.to(x)
        init_shape = x.shape
        reshaped_x = x.reshape((-1, x.shape[-1]))
        xmax, xmin = reshaped_x.amax(1, keepdim=True), reshaped_x.amin(1, keepdim=True)
        tmp = torch.zeros_like(xmax)
        xmax, xmin = torch.maximum(xmax, tmp), torch.minimum(xmin, tmp)

        if self.lac:
            xmax = xmax * self.sigmoid(self.clip_factor)
            xmin = xmin * self.sigmoid(self.clip_factor)
        elif self._clip_ratio is not None:
            xmax = xmax * self._clip_ratio
            xmin = xmin * self._clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            # tmp = xmax == 0
            scale = (xmax / q_max)
            # scale[tmp] = 1
            scale = scale.repeat(1, reshaped_x.shape[-1]).reshape(init_shape)

            # don't use broadcast scale, it has precision issue for backward
            # scale = scale.reshape(*init_shape[:-1], 1)
            
            zero = torch.zeros_like(scale)
        else:
            # tmp = (xmin == 0) & (xmax == 0)
            # xmin[tmp] = -1
            # xmax[tmp] = +1
            scale = (xmax - xmin) / q_max
            zero = torch.round(-xmin / scale)
            if self.is_signed:
                zero = zero - 2 ** (self.bits - 1)
            scale = scale.repeat(1, reshaped_x.shape[-1]).reshape(init_shape)   
            zero = zero.repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
            
            # don't use broadcast scale and zero, it has precision issue for backward
            # scale = scale.reshape(*init_shape[:-1], 1)
            # zero = zero.reshape(*init_shape[:-1], 1)

        return scale, zero


class WeightQuantizer(torch.nn.Module):
    '''From GPTQ Repo'''

    def __init__(self,  in_size, 
                        out_size, 
                        bits=8, 
                        perchannel=False, 
                        sym=True, 
                        mse=False, 
                        norm=2.4, 
                        grid=100, 
                        maxshrink=.8, 
                        lwc=False, 
                        autoround=False,
                        is_signed=True):
        super(WeightQuantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(out_size, 1))
        self.register_buffer('zero', torch.zeros(out_size, 1))
        self.in_size = in_size
        self.out_size = out_size
        self.enable = True
        self.enable_find = True
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.maxq = get_maxq(self.bits, self.sym)
        self.lwc = lwc
        self.autoround = autoround
        self.is_signed = is_signed

        if self.lwc:
            init_value = 4.
            self.clip_factor_w_max = torch.nn.Parameter(torch.ones((out_size, 1))*init_value, requires_grad=True)
            self.clip_factor_w_min = torch.nn.Parameter(torch.ones((out_size, 1))*init_value, requires_grad=True)
        if self.lwc or self.autoround:
            self.sigmoid = torch.nn.Sigmoid()
        if autoround:
            self.round_value_A = torch.nn.Parameter(torch.ones((out_size, 32))*0, requires_grad=True)
            self.round_value_B = torch.nn.Parameter(torch.ones((32, in_size))*0, requires_grad=True)
            torch.nn.init.normal_(self.round_value_B, 0, 0.01)

    def reparameterize(self):
        if self.lwc:
            clip_factor_w_max = self.clip_factor_w_max
            clip_factor_w_min = self.clip_factor_w_min
            del self.clip_factor_w_max
            del self.clip_factor_w_min
            self.register_buffer('clip_factor_w_max', clip_factor_w_max)
            self.register_buffer('clip_factor_w_min', clip_factor_w_min)

    def __repr__(self):
        res = f"{self.__class__.__name__}(bits={self.bits}, sym={self.sym}, lwc={self.lwc}, autoround={self.autoround}, is_signed={self.is_signed})"
        return res

    def apply_wclip(self, weight):
        wmin, wmax = weight.min(1, keepdim=True)[0], weight.max(1, keepdim=True)[0]
        wmax *= self.sigmoid(self.clip_factor_w_max)
        wmin *= self.sigmoid(self.clip_factor_w_min)
        weight = torch.clamp(weight, min=wmin, max=wmax)
        return weight

    def enable_find_params(self, enable=True):
        self.enable_find = enable

    def configure(
        self,
        bits, perchannel=False, sym=True,
        mse=False, norm=2.4, grid=100, maxshrink=.8
    ):
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.maxq = get_maxq(self.bits, self.sym)

    def get_scale_zero(self, x):
        if self.scale is None or self.zero is None:
            self.find_params(x)
        return self.scale, self.zero

    def find_params(self, x):
        if self.bits == 16 or (not self.enable):
            return
        dev = x.device
        self.maxq = get_maxq(self.bits, self.sym).to(dev)

        shape = x.shape
        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            # tmp = (xmin == 0) & (xmax == 0)
            # xmin[tmp] = -1
            # xmax[tmp] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)
            if self.is_signed:
                self.zero = self.zero - 2 ** (self.bits - 1)

        if self.mse:
            best = torch.full([x.shape[0]], float('inf'), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                if self.sym:
                    scale1 = xmax1 / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    q = sym_quant_dequant(x, scale1.unsqueeze(1), self.maxq)
                else:

                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
        if not self.perchannel:
            tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)
        return

    def quantize(self, x, y=None):
        if self.enable and self.bits < 16:
            x_dtype = x.dtype
            if self.enable_find:
                self.find_params(x)
            if not self.ready():
                raise ValueError("WeightQuantizer is not ready, please call find_params first.")
            if self.autoround:
                round_value = self.round_value_A @ self.round_value_B
                round_value = self.sigmoid(round_value) - 0.5
            else:
                round_value = None
            if self.sym:
                return sym_quant_dequant(x, self.scale, self.bits, round_value, self.is_signed).to(x_dtype)
            return asym_quant_dequant(x, self.scale, self.zero, self.bits, round_value, self.is_signed).to(x_dtype)
        return x
    
    def forward(self, x, y=None, quantize=True):
        if quantize:
            return self.quantize(x, y)
        else:
            return x

    def enable_quant(self, enable=True):
        self.enable = enable

    def ready(self):
        return torch.all(self.scale != 0)

    def get_fake_quant_weight(self, x):
        x = self.quantize(x)
        self.enable = False
        if self.autoround:
            del self.round_value_A
            del self.round_value_B
        return x

def set_quantizer_state(model, enable=True):
    for m in model.modules():
        if isinstance(m, (WeightQuantizer, ActivationQuantizer)):
            m.enable = enable
    return model


def set_weight_quantizer_state(model, enable=True):
    for m in model.modules():
        if isinstance(m, WeightQuantizer):
            m.enable = enable
    return model


def set_act_quantizer_state(model, enable=True):
    for m in model.modules():
        if isinstance(m, ActivationQuantizer):
            m.enable = enable
    return model

