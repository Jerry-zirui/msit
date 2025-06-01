from enum import Enum
import torch
import torch.nn as nn
import torch.nn.functional as F

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.utils.quant_utils import WeightQuantizer, ActivationQuantizer
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.utils.trans_utils import kronecker_matmul

class ForwardMode(Enum):
    ORG = "org"
    CALIB = "calib"
    EVAL = "eval"


class FakeQuantizedLinearConfig:
    def __init__(self,  w_bits=16, 
                        a_bits=16, 
                        w_asym=False, 
                        a_asym=False, 
                        lwc=False, 
                        lac=False, 
                        a_groupsize=-1, 
                        a_per_tensor=False, 
                        w_autoround=False):
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.w_asym = w_asym
        self.a_asym = a_asym
        self.lwc = lwc
        self.lac = lac
        self.a_groupsize = a_groupsize
        self.a_per_tensor = a_per_tensor
        self.w_autoround = w_autoround


class FakeQuantizedLinear(nn.Module):
    def __init__(self, config, linear: nn.Linear):
        super(FakeQuantizedLinear, self).__init__()
        self.config = config
        weight = linear.weight
        self.weight = weight
        if linear.bias is not None:
            bias = linear.bias
            self.bias = bias
        else:
            self.bias = None
        self.weight_quantizer = WeightQuantizer(bits=config.w_bits,
                                                in_size=linear.weight.shape[1], 
                                                out_size=linear.weight.shape[0], 
                                                perchannel=True, 
                                                sym=not(config.w_asym), 
                                                mse=False, 
                                                lwc=config.lwc,
                                                autoround=config.w_autoround)
        self.act_quantizer = ActivationQuantizer(bits=config.a_bits, 
                                                 sym=not(config.a_asym), 
                                                 lac=config.lac, 
                                                 groupsize=config.a_groupsize,
                                                 per_tensor=config.a_per_tensor)
        self._mode = ForwardMode.ORG

    def extra_repr(self):
        return f"weight shape: {tuple(self.weight.shape)}, bias={self.bias is not None}"

    def set_act_clip_factor(self, clip_factor):
        if self.act_quantizer.lac:
            self.act_quantizer.clip_factor = clip_factor

    def _ori_forward(self, hidden_states):
        hidden_states = self.act_quantizer(hidden_states, quantize=False)
        weight = self.weight_quantizer(self.weight, quantize=False)
        return F.linear(hidden_states, weight, self.bias)
    
    def _fake_quant_forward(self, hidden_states, weight, bias):
        hidden_states = self.act_quantizer(hidden_states)
        weight = self.weight_quantizer(weight)
        return F.linear(hidden_states, weight, bias)
    
    def forward(self, hidden_states):
        weight = self.weight
        bias = self.bias
        if self._mode == ForwardMode.ORG:
            return self._ori_forward(hidden_states)
        else:
            return self._fake_quant_forward(hidden_states, weight, bias)
        
    def to_org_mode(self):
        self._mode = ForwardMode.ORG

    def to_calib_mode(self):
        self._mode = ForwardMode.CALIB
   
    def reparameterize(self, quant_weight=False):
        self.weight_quantizer.reparameterize()
        self.act_quantizer.reparameterize()

    def to_eval_mode(self):
        if not self._mode == ForwardMode.EVAL:
            with torch.no_grad():
                self.reparameterize()
            self._mode = ForwardMode.EVAL

    def fake_quant_weight(self):
        self.weight.data = self.weight_quantizer.get_fake_quant_weight(self.weight.data)


class FlatQuantizedLinear(FakeQuantizedLinear):
    def __init__(self, args, linear: nn.Linear):
        super(FlatQuantizedLinear, self).__init__(args, linear)
        self.weight_in_trans = None
        self.weight_out_trans = None
        self.act_in_trans = None
        self.save_trans = None

    def set_trans(self, weight_in_trans=None, 
                  weight_out_trans=None, 
                  act_in_trans=None,
                  save_trans=None):
        if weight_in_trans is not None:
            self.weight_in_trans = weight_in_trans
        if weight_out_trans is not None:
            self.weight_out_trans = weight_out_trans
        if act_in_trans is not None:
            self.act_in_trans = act_in_trans
        if save_trans is not None:
            self.save_trans = save_trans

    def _calib_forward(self, hidden_states, weight_in_trans=None, weight_out_trans=None, act_in_trans=None):
        if act_in_trans is not None:
            hidden_states = act_in_trans(hidden_states)
        weight = self.weight.data
        # quantization-adaptive transform
        if weight_in_trans is not None:
            weight = weight_in_trans(weight, inv_t=True)
        if self.weight_quantizer.lwc:
            weight = self.weight_quantizer.apply_wclip(weight)
        # learnable weight clipping 
        if weight_out_trans is not None:
            weight = weight_out_trans(weight.T).T
        if weight_out_trans is not None and self.bias is not None:
            bias = weight_out_trans(self.bias.data)
        else:
            bias = self.bias
        # quantize
        output = self._fake_quant_forward(hidden_states, weight, bias)
        return output

    def _eval_forward(self, hidden_states, act_in_trans=None):
        if act_in_trans is not None:
            hidden_states = act_in_trans(hidden_states)
        weight = self.weight
        bias = self.bias
        # quantize
        output = self._fake_quant_forward(hidden_states, weight, bias)
        return output

    def forward(self, hidden_states):
        weight_in_trans = self.weight_in_trans
        weight_out_trans = self.weight_out_trans
        act_in_trans = self.act_in_trans
        if self._mode == ForwardMode.ORG:
            return self._ori_forward(hidden_states)
        elif self._mode == ForwardMode.CALIB:
            return self._calib_forward(hidden_states, weight_in_trans=weight_in_trans, weight_out_trans=weight_out_trans, act_in_trans=act_in_trans)
        else:
            return self._eval_forward(hidden_states, act_in_trans=act_in_trans)

    def to_org_mode(self):
        self._mode = ForwardMode.ORG

    def to_calib_mode(self):
        self._mode = ForwardMode.CALIB

    def reparameterize(self):
        if not self._mode == ForwardMode.EVAL:
            weight_in_trans = self.weight_in_trans
            weight_out_trans = self.weight_out_trans
            weight = self.weight.data
            ori_dtype = weight.dtype
            weight = weight.to(torch.float64)
            # quantization-adaptive transform
            if weight_in_trans is not None:
                weight = weight_in_trans(weight, inv_t=True)
            if self.weight_quantizer.lwc:
                weight = self.weight_quantizer.apply_wclip(weight)
            if weight_out_trans is not None:
                weight = weight_out_trans(weight.T).T
            if weight_out_trans is not None and self.bias is not None:
                self.bias.data = weight_out_trans(self.bias.data)                
            self.weight.data = weight.to(ori_dtype)
            del self.weight_in_trans
            del self.weight_out_trans
            self.weight_in_trans = None
            self.weight_out_trans = None
            self.act_quantizer.reparameterize()
            self.weight_quantizer.reparameterize()
    


class FlatNormWrapper(nn.Module):
    def __init__(self, norm, trans: nn.Module=None):
        super(FlatNormWrapper, self).__init__()
        self.norm = norm
        self.trans = trans
        self._mode = ForwardMode.ORG
        weight = norm.weight
        del self.norm.weight
        self.norm.register_buffer('weight', weight)
        if hasattr(self.norm, "bias") and self.norm.bias is not None:
            bias = norm.bias
            self.norm.register_buffer('bias', bias)

    @property
    def weight(self):
        return self.norm.weight

    @property
    def bias(self):
        return self.norm.bias

    def forward(self, hidden_states):
        if self._mode == ForwardMode.ORG:
            return self._ori_forward(hidden_states)
        else:
            return self._calib_eval_forward(hidden_states)
    
    def _ori_forward(self, hidden_states):
        return self.norm(hidden_states)
    
    def _calib_eval_forward(self, hidden_states):
        hidden_states = self.norm(hidden_states)
        if self.trans is not None:
            hidden_states = self.trans(hidden_states)
        return hidden_states
    
    def to_org_mode(self):
        self._mode = ForwardMode.ORG

    def to_calib_mode(self):
        self._mode = ForwardMode.CALIB
        
    def to_eval_mode(self):
        self.reparameterize()
        self._mode = ForwardMode.EVAL

    def reparameterize(self):
        if not self._mode == ForwardMode.EVAL:
            # if self.trans is not None and self.trans.diag_trans is not None:
            #     diag_scale = self.trans.diag_trans.diag_scale.data
            #     self.norm.weight.data = (self.norm.weight.data * diag_scale).to(self.norm.weight.data)
            self._mode = ForwardMode.EVAL