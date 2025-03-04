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

from msit.utils.env import evars
from msit.utils.constants import CompConst, DumpConst
from msit.core.probe.dump import SavedModelActuatorNPU
from msit.base import BaseComponent, Component


@Component.register(CompConst.SAVED_MODEL_ACTUATOR_COMP_NPU)
class SavedModelActuatorCompNPU(BaseComponent):
    def __init__(self, priority, model_path, input_shape, input_path, **kwargs):
        super().__init__(priority)
        self.model_path = model_path
        self.input_shape = input_shape
        self.input_path = input_path
        self.actuator = SavedModelActuatorNPU(self.model_path, input_shape=self.input_shape, \
                                              input_path=self.input_path, **kwargs)

    def activate(self, *args, **kwargs):
        self.actuator.load_saved_model()
        inputs_tensor_info = self.actuator.get_input_tensor_info()
        input_map = self.actuator.get_inputs_data(inputs_tensor_info)
        _ = self.actuator.run_model(input_map)
        self.actuator.convert_txt2json()


@Component.register(CompConst.SAVED_MODEL_SET_GE_COMP_NPU)
class SavedModelSetGECompNPU(BaseComponent):
    def __init__(self, priority, work_path, dump_ge_graph, dump_graph_level, dump_graph_path):
        super().__init__(priority)
        self.work_path = work_path
        self.dump_ge_graph = dump_ge_graph
        self.dump_graph_level = dump_graph_level
        self.dump_graph_path = dump_graph_path

    def activate(self, *args, **kwargs):
        evars.set(DumpConst.ENVVAR_ASCEND_WORK_PATH, self.work_path)
        evars.set(DumpConst.ENVVAR_DUMP_GE_GRAPH, self.dump_ge_graph)
        evars.set(DumpConst.ENVVAR_DUMP_GRAPH_LEVEL, self.dump_graph_level)
        evars.set(DumpConst.ENVVAR_DUMP_GRAPH_PATH, self.dump_graph_path)
