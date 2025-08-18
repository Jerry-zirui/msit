#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import abc
from typing import Optional, List, Any, Generator

import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from msmodelslim.core.base.processor import BaseProcessor
from msmodelslim.core.base.protocol import BatchProcessRequest, ProcessRequest
from msmodelslim.utils.logging import get_logger


def align_input_to_module_device(batch_request: BatchProcessRequest) -> None:
    """
    将批量处理请求中的输入数据对齐到模块所在的设备上。
    
    该函数会递归地遍历所有输入数据，将张量移动到模块所在的设备上，
    确保输入数据和模块参数在同一设备上进行计算。
    
    参数:
        batch_request: 批量处理请求，包含模块和输入数据
    """
    if batch_request.module is None or batch_request.datas is None:
        return

    # 获取模块所在的设备
    module_device = next(batch_request.module.parameters()).device

    get_logger().debug(f"Align input for {batch_request.name} to device {module_device}")

    def _to_device(data, device, depth=0):
        """递归地将数据移动到指定设备"""
        MAX_RECURSION_DEPTH = 10
        if depth > MAX_RECURSION_DEPTH:
            raise RecursionError(f"Maximum recursion depth {MAX_RECURSION_DEPTH} exceeded")

        if isinstance(data, dict):
            return {k: _to_device(v, device, depth=depth + 1) for k, v in data.items()}
        elif isinstance(data, list):
            return [_to_device(item, device, depth=depth + 1) for item in data]
        elif isinstance(data, tuple):
            return tuple(_to_device(item, device, depth=depth + 1) for item in data)
        elif isinstance(data, torch.Tensor):
            return data.to(device)
        else:
            return data

    # 遍历所有数据，将张量移动到模块设备
    for i, (args, kwargs) in enumerate(batch_request.datas):
        # 处理位置参数
        aligned_args = _to_device(args, module_device)
        # 处理关键字参数
        aligned_kwargs = _to_device(kwargs, module_device)
        # 更新数据
        batch_request.datas[i] = (aligned_args, aligned_kwargs)


class ProcessUnit:

    def __init__(self, processor: BaseProcessor, input_datas: Optional[List[Any]] = None):
        self.processor = processor
        self.input_datas = input_datas
        self.generators = self.build_generators()
        self.batch_outputs = [None for _ in self.generators]

    def __repr__(self):
        return self.processor.__repr__()

    @staticmethod
    def _create_dataloader(dataset, rank, world_size, batch_size):
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return dataset
        sampler = DistributedSampler(dataset, shuffle=False)
        return DataLoader(dataset, sampler=sampler, batch_size=None)

    @abc.abstractmethod
    def build_generators(self) -> List[Generator[ProcessRequest, Any, None]]:
        pass

    def make_progress(self) -> bool:
        requests = []

        for gen, output in zip(self.generators, self.batch_outputs):
            try:
                request = gen.send(output)
                requests.append(request)
            except StopIteration:
                return False

        batch_request = BatchProcessRequest(requests[0].name,
                                            requests[0].module,
                                            [(request.args, request.kwargs,) for request in requests],
                                            [None for _ in requests])

        get_logger().info(f"[Runner] Run processor {self.processor} for \"{batch_request.name}\"")

        align_input_to_module_device(batch_request)

        self.processor.preprocess(batch_request)
        self.processor.process(batch_request)
        self.processor.postprocess(batch_request)
        self.batch_outputs = batch_request.outputs
        return True


@torch.no_grad()
def generated_schedule(process_unit: List[ProcessUnit]):
    """
    使用生成式前向函数运行模型。
    
    该函数从处理单元列表中提取输入数据，每个处理单元包含一个处理器和可选的输入数据。
    函数会交错调度各个处理单元，即先调度unit1的第一步，然后调度unit2的第一步，以此类推。
    当某个unit完成时，会将其从调度队列中删除。
    
    参数:
        process_unit: 处理单元列表，每个元素包含一个处理器和可选的输入数据
    """

    get_logger().info(f"[Runner] Scheduler {len(process_unit)} unit: {process_unit}")

    unit_list = [unit for unit in process_unit]

    _ = [unit.processor.pre_run() for unit in process_unit]

    while unit_list:
        for unit in unit_list:
            if not unit.make_progress():
                unit_list.remove(unit)

    _ = [unit.processor.post_run() for unit in process_unit]
