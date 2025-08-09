from collections import namedtuple
from abc import ABC, abstractmethod
from typing import Dict

from overrides import override
from ..machine import MachineConfig


class OpInvokeInfo:
    def __init__(self, func, args, kwargs, out):
        self.func = func
        self.args = args
        self.kwargs = {} if kwargs is None else kwargs
        self.out = out

    def __repr__(self):
        return f"OpInvokeInfo({self.func}, {self.args}, {self.kwargs}, {self.out})"


class PerformanceModel(ABC):
    """
    Performance model used to estimate the execution time of op invocations
    on a given machine.
    """

    def __init__(self, machine_config: MachineConfig):
        self.machine_config = machine_config

    @abstractmethod
    def estimate(self, op_invoke_info: OpInvokeInfo) -> float:
        """
        Estimate the execution time of an op invocation on the given machine.
        # TODO: add runtime states for more accurate cache hit/miss estimation
        Returns:
            op execution time in seconds
        """
        pass
