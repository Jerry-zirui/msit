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

from onnx import ValueInfoProto

from msit.common.log import logger
from msit.common.dirs import DirPool
from msit.common.constants import DumpConst
from msit.core.probe.base import OfflineModelDataDumper, DataWriter
from msit.utils.toolkits import convert_bytes
from msit.utils.io import load_onnx_model, load_onnx_session, save_onnx_model, load_npy_from_buffer, save_npy


class OnnxDataDumper(OfflineModelDataDumper):
    def __init__(self, args):
        super(OnnxDataDumper, self).__init__(args)
        self.origin_model = load_onnx_model(args.exec[0])
        self.model_session = load_onnx_session(args.exec[0], args.onnx_fusion_switch)

    def get_input_tensor_info(self):
        inputs_tensor_info = []
        for input_item in self.model_session.get_inputs():
            tensor_name, tensor_type, tensor_shape = input_item.name, input_item.type, tuple(input_item.shape)
            tensor_shape_info = self.process_tensor_shape(tensor_name, tensor_type, tensor_shape)
            inputs_tensor_info.extend(tensor_shape_info)
        logger.info(f"Model input tensor info: {inputs_tensor_info}.")
        return inputs_tensor_info

    def export_new_model(self):
        del self.origin_model.graph.output[:]
        for node in self.origin_model.graph.node:
            for tensor_name in node.output:
                value_info = ValueInfoProto(name=tensor_name)
                self.origin_model.graph.output.append(value_info)
        model_size = self.origin_model.ByteSize()
        logger.info(f"The size of the modified ONNX model to be saved is {convert_bytes(model_size)}.")
        if model_size < 0 or model_size > DumpConst.MAX_PROTOBUF_2G:
            logger.warning("The modified ONNX model size has exceeded 2GB, posing a risk of numerical overflow.")
        DirPool.make_model_dir()
        new_model_path = DirPool.get_new_model_path(self.args.exec[0])
        save_onnx_model(self.origin_model, new_model_path)
        logger.info(f"The modified ONNX model has been successfully saved to {new_model_path}.")
        return new_model_path

    def run_model(self, new_model_path, input_map):
        new_model_session = load_onnx_session(new_model_path, self.args.onnx_fusion_switch)
        output_name = [node.name for node in new_model_session.get_outputs()]
        return new_model_session.run(output_name, input_map)


class OnnxDataWriter(DataWriter):
    def __init__(self, args):
        super(OnnxDataWriter, self).__init__(args)
        self.origin_model = load_onnx_model(args.exec[0])
        self.model_session = load_onnx_session(args.exec[0], args.onnx_fusion_switch)

    @classmethod
    def save_dump_data(cls, name, input_or_output, ind, npy_data):
        DirPool.make_tensor_dir()
        cls.cache_dump_json[DumpConst.DUMP_DATA_DIR] = DirPool.get_tensor_dir()
        DirPool.make_rank_dir()
        rank_dir = DirPool.get_rank_dir()
        file_name = cls.generate_name(name, input_or_output, ind)
        cls.tensor_path = cls.generate_path(rank_dir, file_name)
        save_npy(npy_data, cls.tensor_path)

    def augment_input_map(self, input_map, output_map):
        for temp in self.origin_model.graph.initializer:
            npy_data = load_npy_from_buffer(temp.raw_data, DumpConst.ONNX_DTYPE.get(temp.data_type), temp.dims)
            input_map[self.get_valid_name(temp.name)] = npy_data
        input_map = {**input_map, **output_map}
        return input_map

    def get_output_map(self, output_list):
        output_map, res_idx = {}, 0
        for node in self.origin_model.graph.node:
            for node_output in node.output:
                output_map[self.get_valid_name(node_output)] = output_list[res_idx]
                res_idx += 1
        return output_map

    def summ_dump_data(self, dump_data):
        input_map, output_list = dump_data
        output_map = self.get_output_map(output_list)
        input_map = self.augment_input_map(input_map, output_map)
        for node in self.origin_model.graph.node:
            self.cache_dump_json[DumpConst.DATA].setdefault(self.get_valid_name(node.name), {})
            if self.args.dump_mode in DumpConst.INPUT_ALL:
                self._through_input(node, input_map)
            if self.args.dump_mode in DumpConst.OUTPUT_ALL:
                self._through_output(node, output_map)

    def _through_input(self, node, input_map):
        for i, node_input in enumerate(node.input):
            self.save_stat(node.name, DumpConst.INPUT_ARGS, node_input, input_map.get(self.get_valid_name(node_input)))
            if self.args.task == DumpConst.TENSOR:
                self.save_dump_data(node.name, DumpConst.INPUT, i, input_map.get(self.get_valid_name(node_input)))
        self.save_stat(last_save=True)

    def _through_output(self, node, output_map):
        net_output_node = [item.name for item in self.model_session.get_outputs()]
        for j, node_output in enumerate(node.output):
            self.save_stat(node.name, DumpConst.OUTPUT_ARGS, node_output, \
                           output_map.get(self.get_valid_name(node_output)))
            if self.args.task == DumpConst.TENSOR:
                self.save_dump_data(node.name, DumpConst.OUTPUT, j, output_map.get(self.get_valid_name(node_output)))
                if node_output in net_output_node:
                    logger.info(
                        f"net_output node is: {net_output_node.index(node_output)}, file: {self.tensor_path}."
                    )
        self.save_stat(last_save=True)
