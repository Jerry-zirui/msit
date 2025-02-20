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

from msit.utils.hijack import hijacker
from msit.utils.constants import CompConst, DumpConst
from msit.core.probe.base import BaseDumper
from msit.core.probe.dump import OnnxModelActuator, OnnxDataWriter
from msit.base import BaseComponent, ProducerComp, ConsumerComp, Component


@Component.register(CompConst.ONNX_ACTUATOR_COMP)
class OnnxActuatorComp(BaseComponent):
    def __init__(self, priority, model_path, input_shape=None, input_path=None, onnx_fusion_switch: bool = True):
        super().__init__(priority)
        self.model_path = model_path
        self.input_shape = input_shape
        self.input_path = input_path
        self.onnx_fusion_switch = onnx_fusion_switch
        self.actuator = OnnxModelActuator(self.model_path, self.input_shape, self.input_path, \
                                          onnx_fusion_switch=self.onnx_fusion_switch)

    def activate(self, *args, **kwargs):
        self.actuator.load_model()
        inputs_tensor_info = self.actuator.get_input_tensor_info()
        input_map = self.actuator.get_inputs_data(inputs_tensor_info)
        uninfer_model_path = self.actuator.export_uninfer_model()
        _ = self.actuator.run_model(uninfer_model_path, input_map)


@Component.register(CompConst.ONNX_DUMPER_COMP)
class OnnxDumperComp(ProducerComp, BaseDumper):
    def __init__(self, priority):
        ProducerComp.__init__(self, priority)
        BaseDumper.__init__(self)
        self.input_map = None
        self.output_list = None
        self.origin_model = None
        self.model_session = None

    def activate(self, *args, **kwargs):
        self.register_hook()

    def register_hook(self):
        for hook in self.op_param["onnx"]:
            stub_str = hook.get("stub")
            if stub_str.startswith("self."):
                stub = getattr(self, stub_str.split("self.")[1])
            else:
                raise ValueError(f"Invalid stub format: {stub_str}")
            self.collected_data[hook.get("name")] = hijacker(stub=stub, module=hook.get("module"), 
                                                             cls=hook.get("cls"), function=hook.get("function"), 
                                                             action=getattr(DumpConst, hook["action"]), 
                                                             priority=hook.get("priority"))

        # self.handler_session = hijacker(stub=self._hook_fun, module="onnxruntime", \
        #                                 cls="InferenceSession", function="__init__", action=DumpConst.PRE_HOOK, \
        #                                 priority=10)
        # self.handler.append(self.handler_session)
        # self.handler.append(hijacker(stub=self._capture_input_map, module="onnxruntime", \
        #                              cls="InferenceSession", function="run", action=DumpConst.PRE_HOOK, priority=10))
        # self.handler.append(hijacker(stub=self._capture_output_list, module="onnxruntime", \
        #                              cls="InferenceSession", function="run", action=DumpConst.POST_HOOK, priority=20))
        self.handler.append(hijacker(stub=self._capture_origin_model, module="onnx", \
                                     function="load_model", action=DumpConst.POST_HOOK, priority=20))

    def load_data(self):
        self.model_session = self.collected_data["model_session"].call_data.get(1).get("args")[0]
        self.input_map = self.collected_data["input_map"].call_data.get(1).get("args")[2]
        self.output_list = self.collected_data["output_list"].call_data.get(1).get("return")
        # self.origin_model = self.collected_data["origin_model"].call_data
        ret = self.input_map, self.output_list, self.origin_model, self.model_session
        if all(ret):
            self.input_map, self.output_list, self.origin_model, self.model_session = None, None, None, None
            return ret
        else:
            return

    def deactivate(self, *args, **kwargs):
        self.release_hook()

    def _capture_output_list(self, output, *args, **kwargs):
        self.output_list = output
        return output

    def _capture_origin_model(self, origin_model, *args, **kwargs):
        self.origin_model = origin_model
        return origin_model


@Component.register(CompConst.ONNX_WRITER_COMP)
class OnnxWriterComp(ConsumerComp):
    def __init__(self, priority, task, dump_mode):
        super().__init__(priority)
        self.writer = OnnxDataWriter(task, dump_mode)

    def consume(self, packages):
        input_map, output_list, origin_model, model_session = packages[0][1]
        input_map, output_map = self.writer.get_input_output_map(input_map, output_list, origin_model)
        self.writer.summ_dump_data(input_map, output_map, origin_model, model_session)
