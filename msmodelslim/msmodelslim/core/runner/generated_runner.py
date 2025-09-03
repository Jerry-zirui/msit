#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
from abc import abstractmethod
from typing import List, Optional, Any, Generator

import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from msmodelslim.app import DeviceType
from msmodelslim.core.base.processor import BaseProcessor
from msmodelslim.core.base.protocol import ProcessRequest, BatchProcessRequest, DataUnit
from msmodelslim.core.runner.base import BaseRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.quant.processor import AutoProcessorConfig
from msmodelslim.quant.processor.base import AutoSessionProcessor
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.cache.memory import load_cached, clear_cache
from msmodelslim.utils.exception import ToDoError, UnsupportedError, InvalidDatasetError
from msmodelslim.utils.logging import get_logger

KEY_DATA_LOADER = "data_loader"


class GeneratedProcessUnit:
    def __init__(
            self,
            model: nn.Module,
            processor: BaseProcessor,
            generators: List[Generator[ProcessRequest, Any, None]],
            data_recorder: Optional[DataUnit],
    ):
        self.model = model
        self.processor = processor
        self.generators = generators
        self.data_recorder = data_recorder

    def pre_run(self):
        self.processor.pre_run()

    def post_run(self):
        self.processor.post_run()

    def make_progress(self) -> bool:
        requests = []
        inputs = self.data_recorder.input if self.data_recorder.input else [None for _ in self.generators]
        for gen, response in zip(self.generators, inputs):
            try:
                request = gen.send(response)
                requests.append(request)
            except StopIteration:
                return False

        batch_request = BatchProcessRequest(name=requests[0].name,
                                            module=requests[0].module,
                                            datas=[(request.args, request.kwargs,) for request in requests],
                                            outputs=None)

        get_logger().info(f"[Runner] Run processor {self.processor} for \"{batch_request.name}\"")

        self.processor.preprocess(batch_request)
        self.processor.process(batch_request)
        self.processor.postprocess(batch_request)

        if batch_request.outputs is not None:
            self.data_recorder.output = batch_request.outputs
        return True

    def __repr__(self):
        return self.processor.__repr__()


class GeneratedRunner(BaseRunner):

    def __init__(
            self,
            adapter: PipelineInterface,
    ):
        super().__init__()
        self.process_config_list: List[AutoProcessorConfig] = []
        self.adapter = adapter

    @abstractmethod
    def preprocess_processor(self, processor_list: List[AutoProcessorConfig], model: nn.Module,
                             device: DeviceType = DeviceType.NPU):
        pass

    def add_processor(self, processor_cfg: AutoProcessorConfig, append: bool = True):
        if append:
            self.process_config_list.append(processor_cfg)
        else:
            self.process_config_list.insert(0, processor_cfg)

    def build_process_unit(self,
                           config_list: List[AutoProcessorConfig],
                           model: nn.Module,
                           adapter: PipelineInterface,
                           data_recorder: DataUnit,
                           calib_data: Optional[List[Any]] = None,
                           ) -> List[GeneratedProcessUnit]:
        processors: List[AutoSessionProcessor] = []
        for processor_config in config_list:
            processor = AutoSessionProcessor.from_config(model, processor_config, adapter)
            processors.append(processor)

        enable_kv_cache(model, adapter, processors)

        process_unit: List[GeneratedProcessUnit] = []
        for processor in processors:
            if not processor.is_data_free():
                if calib_data is None:
                    raise InvalidDatasetError(f"Calib data is needed because {processor} is not data-free")
                dataloader = load_cached(key=KEY_DATA_LOADER, init_func=self._get_input_datas, args=(calib_data,))
                generators = [self.adapter.generate_model_forward(model, to_device(data, model.device))
                              for data in dataloader]
            else:
                generators = [self.adapter.generate_model_visit(model)]

            process_unit.append(GeneratedProcessUnit(
                model=model,
                processor=processor,
                generators=generators,
                data_recorder=data_recorder,
            ))
        clear_cache(KEY_DATA_LOADER)

        return process_unit

    def run(self, model: nn.Module = None, calib_data: Optional[List[Any]] = None,
            device: DeviceType = DeviceType.NPU):

        # to avoid oom
        load_cached(key=KEY_DATA_LOADER, init_func=self._get_input_datas, args=(calib_data,))

        if model is None:
            get_logger().info('Start to load model')
            model = self.adapter.load_model(device=device)
            get_logger().info('Load model success')

        processor_list = self.process_config_list.copy()
        self.preprocess_processor(processor_list, model)

        data_recorder = DataUnit(None, None)
        process_unit = self.build_process_unit(processor_list,
                                               model=model,
                                               adapter=self.adapter,
                                               calib_data=calib_data,
                                               data_recorder=data_recorder)

        self.generated_schedule(process_unit, data_recorder)

    @torch.no_grad()
    def generated_schedule(self, process_unit: List[GeneratedProcessUnit], data_recorder: DataUnit):
        """
        使用生成式前向函数运行模型。

        该函数从处理单元列表中提取输入数据，每个处理单元包含一个处理器和可选的输入数据。
        函数会交错调度各个处理单元，即先调度unit1的第一步，然后调度unit2的第一步，以此类推。
        当某个unit完成时，会将其从调度队列中删除。

        参数:
            process_unit: 处理单元列表，每个元素包含一个处理器和可选的输入数据
        """

        get_logger().info(f"Scheduler {len(process_unit)} unit: {process_unit}")

        unit_list = [unit for unit in process_unit]

        _ = [unit.pre_run() for unit in process_unit]

        while unit_list:
            for unit in unit_list:
                if not unit.make_progress():
                    unit_list.remove(unit)

            data_recorder.input = data_recorder.output
            data_recorder.output = None

        _ = [unit.post_run() for unit in process_unit]

    def _get_input_datas(self,
                         calib_data: Optional[List[Any]] = None
                         ) -> DataLoader:
        get_logger().info('Start to handle dataset')
        input_datas = self.adapter.handle_dataset(calib_data)
        data_loader = create_dataloader(input_datas, 0, 1, 1)
        get_logger().info('Handle dataset success')
        return data_loader


def enable_kv_cache(model: nn.Module, adapter: PipelineInterface, processors: List[AutoSessionProcessor]):
    need_kv_cache = any((processor.need_kv_cache() for processor in processors))
    get_logger().info(f"KV cache requirement: {need_kv_cache}")
    try:
        adapter.enable_kv_cache(model, need_kv_cache)
    except (AttributeError, NotImplementedError, ToDoError) as e:
        if need_kv_cache:
            raise UnsupportedError("Some processors need enable kv cache, but failed to enable kv cache") from e
        else:
            get_logger().warning("Failed to disable kv cache, this may cause more memory usage")


def create_dataloader(dataset, rank, world_size, batch_size) -> DataLoader:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return dataset
    sampler = DistributedSampler(dataset, shuffle=False)
    return DataLoader(dataset, sampler=sampler, batch_size=None)
