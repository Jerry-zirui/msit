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

from msit.base import BaseComponent, Component, ConsumerComp, ProducerComp
from msit.common.dirs import DirPool
from msit.module.probe.components.dumper_offline_model import OfflineModelActuatorComp
from msit.module.probe.dump import OmModelActuator, OmModelDataWriter
from msit.module.probe.dump.acl_manager import acl_device_manager
from msit.utils.constants import CompConst
from msit.utils.io import save_json
from msit.utils.path import get_abs_path, join_path


@Component.register(CompConst.OM_ACTUATOR_COMP)
class OmActuatorComp(OfflineModelActuatorComp):
    def __init__(self, priority, model_path, input_shape, input_path, **kwargs):
        super().__init__(priority)
        self.actuator = OmModelActuator(model_path, input_shape, input_path, **kwargs)
        self.acl_resource_manager = acl_device_manager.get_acl_resource_manager(kwargs.get("device_id", 0))

    def activate(self, *args, **kwargs):
        self.acl_resource_manager.initialize()
        self.actuator.load_model()
        inputs_tensor_info = self.actuator.get_input_tensor_info()
        input_map = self.actuator.get_inputs_data(inputs_tensor_info, is_byte_data=True)
        self.actuator.infer(input_map)

    def deactivate(self, *args, **kwargs):
        self.acl_resource_manager.destroy_resource()


@Component.register(CompConst.OM_WRITER_COMP)
class OmWriterComp(ConsumerComp):
    def __init__(self, priority, task):
        super().__init__(priority)
        self.writer = OmModelDataWriter(task)

    def consume(self, packages):
        data_map = packages[0][1]
        for dump_file_path, bytes_data in data_map.items():
            self.writer.summ_dump_data(dump_file_path, bytes_data)
