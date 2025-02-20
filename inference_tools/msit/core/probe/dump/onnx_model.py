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

from msit.common.dirs import DirPool
from msit.core.probe.base import OfflineModelActuator, WriterDump
from msit.utils.log import logger
from msit.utils.constants import DumpConst
from msit.utils.dependencies import dependent
from msit.utils.toolkits import convert_bytes, get_valid_name, is_file
from msit.utils.io import load_onnx_model, load_onnx_session, save_onnx_model, load_npy_from_buffer

onnx = dependent.get("onnx")


class OnnxModelActuator(OfflineModelActuator):
    def __init__(self, model_path, input_shape=..., input_path="", **kwargs):
        super().__init__(model_path, input_shape, input_path, **kwargs)
        self.model_path = model_path
        self.kwargs = kwargs

    def load_model(self):
        self.origin_model = load_onnx_model(self.model_path)
        self.model_session = load_onnx_session(self.model_path, self.kwargs.get("onnx_fusion_switch", True))

    def get_input_tensor_info(self):
        inputs_tensor_info = []
        for input_item in self.model_session.get_inputs():
            tensor_name, tensor_type, tensor_shape = input_item.name, input_item.type, tuple(input_item.shape)
            tensor_shape_info = self.process_tensor_shape(tensor_name, tensor_type, tensor_shape)
            inputs_tensor_info.extend(tensor_shape_info)
        logger.info(f"Model input tensor info: {inputs_tensor_info}.")
        return inputs_tensor_info

    def export_uninfer_model(self):
        DirPool.make_model_dir()
        uninfer_model_path = DirPool.get_uninfer_model_path(self.model_path)
        if not is_file(uninfer_model_path):
            del self.origin_model.graph.output[:]
            for node in self.origin_model.graph.node:
                for tensor_name in node.output:
                    value_info = onnx.ValueInfoProto(name=tensor_name)
                    self.origin_model.graph.output.append(value_info)
            model_size = self.origin_model.ByteSize()
            logger.info(f"The size of the modified ONNX model to be saved is {convert_bytes(model_size)}.")
            if model_size < 0 or model_size > DumpConst.MAX_PROTOBUF_2G:
                logger.warning("The modified ONNX model size has exceeded 2GB, posing a risk of numerical overflow.")
            save_onnx_model(self.origin_model, uninfer_model_path)
            logger.info(f"The modified ONNX model has been successfully saved to {uninfer_model_path}.")
        return uninfer_model_path

    def run_model(self, uninfer_model_path, input_map):
        model_session = load_onnx_session(uninfer_model_path)
        output_name = [node.name for node in model_session.get_outputs()]
        return model_session.run(output_name, input_map)


class OnnxDataWriter(WriterDump):
    def __init__(self, task, dump_mode):
        super().__init__()
        self.task = task
        self.dump_mode = dump_mode
        self.cache_dump_json[DumpConst.TASK] = task
        self.cache_dump_json[DumpConst.LEVEL] = DumpConst.LEVEL_L2
        self.cache_dump_json[DumpConst.FRAMEWORK] = DumpConst.FRAMEWORK_ONNX

    @staticmethod
    def _get_output_map(output_list, origin_model):
        output_map, res_idx = {}, 0
        for node in origin_model.graph.node:
            for node_output in node.output:
                output_map[get_valid_name(node_output)] = output_list[res_idx]
                res_idx += 1
        return output_map

    @staticmethod
    def _augment_input_map(input_map, output_map, origin_model):
        for temp in origin_model.graph.initializer:
            npy_data = load_npy_from_buffer(temp.raw_data, DumpConst.ONNX_DTYPE.get(temp.data_type), temp.dims)
            input_map[get_valid_name(temp.name)] = npy_data
        input_map = {**input_map, **output_map}
        return input_map

    def get_input_output_map(self, input_map, output_list, origin_model):
        output_map = self._get_output_map(output_list, origin_model)
        input_map = self._augment_input_map(input_map, output_map, origin_model)
        return input_map, output_map

    def summ_dump_data(self, input_map, output_map, origin_model, model_session):
        for node in origin_model.graph.node:
            self.cache_dump_json[DumpConst.DATA].setdefault(get_valid_name(node.name), {})
            if self.dump_mode in DumpConst.INPUT_ALL:
                self._through_input(node, input_map)
            if self.dump_mode in DumpConst.OUTPUT_ALL:
                self._through_output(node, output_map, model_session)

    def _through_input(self, node, input_map):
        for i, node_input in enumerate(node.input):
            self.save_stat(node.name, DumpConst.INPUT_ARGS, node_input, input_map.get(get_valid_name(node_input)))
            if self.task == DumpConst.TENSOR:
                self._save_tensor_data(node.name, DumpConst.INPUT, i, input_map.get(get_valid_name(node_input)))
        self.flush_remaining_cache()

    def _through_output(self, node, output_map, model_session):
        net_output_node = [item.name for item in model_session.get_outputs()]
        for j, node_output in enumerate(node.output):
            self.save_stat(node.name, DumpConst.OUTPUT_ARGS, node_output, output_map.get(get_valid_name(node_output)))
            if self.task == DumpConst.TENSOR:
                self._save_tensor_data(node.name, DumpConst.OUTPUT, j, output_map.get(get_valid_name(node_output)))
                if node_output in net_output_node:
                    logger.info(
                        f"net_output node is: {net_output_node.index(node_output)}, file: {self.output_tensor_path}."
                    )
        self.flush_remaining_cache()
