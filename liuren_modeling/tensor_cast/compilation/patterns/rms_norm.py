import torch

from ... import config


class RMSNormPattern:
    """
    Pattern for RMS normalization.
    This pattern computes the RMS normalization of the input tensor.
    """

    eps = 1e-6

    @staticmethod
    def create(dtype, eps: float = 1e-6):
        RMSNormPattern.eps = eps

        def pattern(hidden_states, weight):
            hidden_states = hidden_states.to(torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + RMSNormPattern.eps)
            out = weight * hidden_states.to(dtype)
            return out

        def replacement(hidden_states, weight):
            out = torch.ops.tensor_cast.rms_norm(hidden_states, weight, eps)
            return out

        return (pattern, replacement)


def register_all_patterns():
    from . import register_pattern

    if config.compilation.fusion_patterns.enable_rms_norm:
        for dtype in [torch.float16, torch.bfloat16]:
            pattern, replacement = RMSNormPattern.create(dtype)
            # Register the pattern with the PatternManager
            register_pattern(f"rms_norm_pattern_{dtype}", pattern, replacement, level=0)
