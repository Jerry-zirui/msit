# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from tqdm import tqdm

from msit.common.dirs import DirPool
from msit.common.constants import CompConst
from msit.base import Component, Scheduler
from msit.core.probe.base import LoaderComp, ActuatorComp, DumperComp, ConvertorComp, WriterComp
from msit.core.probe.components.strategy import FullLoadStrategy, OfflineModelActuateStrategy, \
    OfflineModelDumpStrategy, OfflineModelConvertStrategy, OfflineModelWriteStrategy


@Component.register(CompConst.OFFLINE_MODEL_LOADER)
class OfflineModelLoaderComp(LoaderComp):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.load_strategy = FullLoadStrategy()

    def activate(self, *args, **kwargs):
        self.is_loaded = False

    def load_data(self):
        if not self.is_loaded:
            model, input_map = self.load_strategy.load(self.cfg)
            self.is_loaded = True
            return model, input_map
        else:
            return None


@Component.register(CompConst.OFFLINE_MODEL_ACTUATOR)
class OfflineModelActuatorComp(ActuatorComp):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.actuate_strategy = OfflineModelActuateStrategy()

    def consume(self, packages):
        model, input_map = packages[0][2]
        output = self.actuate_strategy.actuate(self.cfg, model=model, input_map=input_map)
        self.publish((input_map, output))

@Component.register(CompConst.OFFLINE_MODEL_DUMPER)
class OfflineModelDumperComp(DumperComp):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.dump_strategy = OfflineModelDumpStrategy()

    def activate(self, *args, **kwargs):
        self.dump_strategy.register_hook(self.cfg)

    def consume(self, packages):
        input_map, output = packages[0][2]
        input_map, output_map, node_list= self.dump_strategy.dump(self.cfg, input_map=input_map, output=output)
        self.publish((input_map, output_map, node_list))

    def deactivate(self, *args, **kwargs):
        self.dump_strategy.release_hook()


@Component.register(CompConst.OFFLINE_MODEL_CONVERTOR)
class OfflineModelConvertorComp(ConvertorComp):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.convert_strategy = OfflineModelConvertStrategy()

    def consume(self, packages):
        input_map, output_map, node_list = packages[0][2]
        input_map, output_map = self.convert_strategy.convert(self.cfg, input_map=input_map, output_map=output_map)
        self.publish((input_map, output_map, node_list))


@Component.register(CompConst.OFFLINE_MODEL_WRITER)
class OfflineModelWriterComp(WriterComp):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.write_strategy = OfflineModelWriteStrategy()

    def consume(self, packages):
        input_map, output_map, node_list = packages[0][2]
        self.write_strategy.write(self.cfg, input_map=input_map, output_map=output_map, node_list=node_list)


def one_input_shape(cfg):
    DirPool.make_dump_dir(cfg.dump_path)
    loader = Component.get(CompConst.OFFLINE_MODEL_LOADER)(cfg)
    actuator = Component.get(CompConst.OFFLINE_MODEL_ACTUATOR)(cfg)
    dumper = Component.get(CompConst.OFFLINE_MODEL_DUMPER)(cfg)
    convertor = Component.get(CompConst.OFFLINE_MODEL_CONVERTOR)(cfg)
    writer = Component.get(CompConst.OFFLINE_MODEL_WRITER)(cfg)
    actuator.subscribe(loader)
    dumper.subscribe(actuator)
    convertor.subscribe(dumper)
    writer.subscribe(convertor)
    waiting_queue =  [loader, actuator, dumper, convertor, writer]
    scheduler = Scheduler()
    scheduler.add(waiting_queue)
    scheduler.remove(waiting_queue)


def rivet_offline_model(cfg):
    if cfg.dym_shape_range:
        min_len = min(len(value) for value in cfg.dym_shape_range.values())
        for i in tqdm(range(min_len), desc="Dump data based on multiple input shapes"):
            cfg.input_shape = {}
            for key in cfg.dym_shape_range:
                cfg.input_shape[key] = cfg.dym_shape_range[key][i]
            one_input_shape(cfg)
    else:
        one_input_shape(cfg)
