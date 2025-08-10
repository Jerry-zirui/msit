import logging
import threading
from typing import Optional
from torch.utils._python_dispatch import TorchDispatchMode
from .machine import MachineConfig
from .performance_model import PerformanceModel, OpInvokeInfo
from .performance_model.memory_tracker import MemoryTracker

logger = logging.getLogger(__name__)

_current_runtime = threading.local()

def current_runtime():
    return getattr(_current_runtime, "value", None)


class Runtime(TorchDispatchMode):
    """
    Runtime of TensorCast that simulates the execution of a PyTorch program.
    """
    def __init__(self, perf_model: PerformanceModel, machine_config: MachineConfig, memory_tracker: Optional[MemoryTracker]=None):
        self.perf_model = perf_model
        self.machine_config = machine_config
        self.memory_tracker: Optional[MemoryTracker] = memory_tracker
        self.execution_traces = []
        # TODO: add multi-stream support
    
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        out = func(*args, **kwargs)
        op_invoke_info = OpInvokeInfo(func, args, kwargs, out)
        if self.memory_tracker:
            self.memory_tracker.track_op_invocation(op_invoke_info)
        estimated_result = self.perf_model.process_op(op_invoke_info)
        self.execution_traces.append((op_invoke_info, estimated_result))
        return out

    def __enter__(self):
        super().__enter__()
        _current_runtime.value = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _current_runtime.value = None
        super().__exit__(exc_type, exc_val, exc_tb)