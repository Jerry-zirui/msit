import logging
from typing import Callable, Dict
from overrides import override
import torch
import itertools

from ..performance_model import PerformanceModel, OpInvokeInfo
from ..machine import MachineConfig
from .utils import run_once

logger = logging.getLogger(__name__)

# @dataclasses.dataclass
# class OpComputeOps:
#     fused_multiply_add_ops: int = 0
#     arithmetic_ops: int = 0


# @dataclasses.dataclass
# class OpPerformanceProperties:
#     compute_ops: Dict[torch.dtype, OpComputeOps] = dataclasses.field(default_factory=dict)
#     memory_read_bytes: int = 0
#     memory_write_bytes: int = 0
#     network_send_bytes: int = 0
#     network_receive_bytes: int = 0
#     static_cost_us: float = 0


_op_estimator_table = {}

def register_op_estimator(op, machine_name):
    def decorator(estimator):
        if machine_name not in _op_estimator_table:
            _op_estimator_table[machine_name] = {}
        assert op not in _op_estimator_table[machine_name]
        _op_estimator_table[machine_name][op] = estimator
        return estimator
    return decorator

def view_op_estimator(op_invoke_info: OpInvokeInfo, machine_config: MachineConfig) -> float:
    # zero cost
    return 0

def _get_op_estimator(op, machine_name) -> Callable[[OpInvokeInfo, MachineConfig], float]:
    if op.is_view or op == torch.ops.aten._unsafe_view.default:
        return view_op_estimator
    if machine_name not in _op_estimator_table:
        machine_name = None
    if op not in _op_estimator_table[machine_name]:
        op = None
    return _op_estimator_table[machine_name][op]

@register_op_estimator(None, None)
def _estimate_default(op_invoke_info: OpInvokeInfo, machine_config: MachineConfig) -> float:
    """The default estimator function that assumes the op is memory-bandwidth bound"""
    run_once(
        (op_invoke_info.func, machine_config.name),
        logging.warning,
        f"No performance estimator defined for {op_invoke_info.func} on {machine_config.name}, "
        f"assuming it is memory-bandwidth bound.",
    )
    mem_access_bytes = 0
    for arg in itertools.chain(op_invoke_info.args, op_invoke_info.kwargs.values(), op_invoke_info.out):
        if isinstance(arg, torch.Tensor):
            mem_access_bytes += arg.element_size() * arg.nelement()
    memory_access_time_s = mem_access_bytes / machine_config.memory_bandwidth_bytes_ps
    return memory_access_time_s

class AnalyticPerformanceModel(PerformanceModel):
    """
    Analytic performance model uses simple roofline model to estimate the
    op execution time.
    """
    def __init__(self, machine_config: MachineConfig):
        super().__init__(machine_config)

    @override
    def estimate(self, op_invoke_info: OpInvokeInfo) -> float:
        op_estimator = _get_op_estimator(op_invoke_info.func, self.machine_config.name)
        time = op_estimator(op_invoke_info, self.machine_config)
        return time
