#!/usr/bin/env python
# coding=utf-8
# Copyright (c) 2024-2025 Huawei Technologies Co., Ltd.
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

"""
Function:
This class mainly involves generate tf adapter npu dump data function.
"""

import glob
import os
import shutil
import json

import npu_device
import numpy as np
import tensorflow as tf

from msquickcmp.atc import atc_utils
from msquickcmp.common import utils
from tensorflow.core.protobuf.rewriter_config_pb2 import RewriterConfig


class NpuTfAdapterDumpData(object):
    """
    This class is used to generate NUP dump data of the tf2.6 save_model.
    """

    def __init__(self, arguments):
        self.serving = arguments.saved_model_signature
        self.tag_set = self.split_tag_set(arguments.saved_model_tag_set)
        self.custom_op_json_path = arguments.custom_op_json
        self.input_data_json = arguments.input_data_json
        self.output_path = os.path.realpath(arguments.out_path)
        self.input = os.path.join(self.output_path, "input")
        self.dump_data_npu = os.path.join(self.output_path, "dump_data", "npu")
        self.model_json_path = os.path.join(self.output_path, "model")
        self.inputs_data = {}
        self.model_path = arguments.offline_model_path
        self.input_path = arguments.input_path
        self.input_shape = arguments.input_shape if arguments.input_shape else None

        self.cann_path = arguments.cann_path
        self._create_dir()

    @staticmethod
    def split_input_shape(input_shapes):
        input_list = input_shapes.split(";")
        input_shape_dict = {}
        for shape in input_list:
            input_name, shape_str = shape.split(":")
            shape_dims = list(map(int, shape_str.split(",")))
            input_shape_dict[input_name] = shape_dims

        return input_shape_dict

    @staticmethod
    def split_tag_set(saved_model_tag_set):
        tag_sets = saved_model_tag_set.split(',')
        if len(tag_sets) > 1:
            return tag_sets
        return {tag_sets[0]}

    @staticmethod
    def get_model_inputs_dtype(model_path, serving, tag_set):
        inputs_dtype = {}
        with tf.compat.v1.Session() as sess:
            tag_set = {tf.compat.v1.saved_model.tag_constants.SERVING} if tag_set == "" else tag_set
            model = tf.compat.v1.saved_model.load(sess, tag_set, model_path)
            inputs = model.signature_def[serving].inputs
            for _, input_tensor in inputs.items():
                np_dtype = tf.dtypes.as_dtype(input_tensor.dtype).as_numpy_dtype
                inputs_dtype[input_tensor.name.split(':')[0]] = np_dtype
        return inputs_dtype

    @staticmethod
    def get_graph_txt(model_json_path):
        txt_files = glob.glob(os.path.join(model_json_path, '**/*.txt'), recursive=True)
        if len(txt_files) > 1:
            sorted_files = sorted(txt_files, key=lambda x: int(x.split('_')[-2]))
            return sorted_files[-1]

        return txt_files[0]

    @staticmethod
    def parse_json_file(custom_op_json_path):
        try:
            with open(custom_op_json_path, 'r', encoding='utf-8') as file:
                return json.load(file)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"File '{custom_op_json_path}' not found, Please check whether the json file path "
                                    f"is "f"valid. {e}") from e
        except json.JSONDecodeError as e:
            raise RuntimeError(f"File '{custom_op_json_path}' is not a valid JSON format. {e}") from e

    @staticmethod
    def check_input_data_json(input_data_json_list):
        for input_dict in input_data_json_list:
            if "name" not in input_dict or "shape" not in input_dict:
                raise Exception("input data json is a invalid json, Please check the json contains 'name' and 'shape'")

    def generate_inputs_data(self):
        if self.input_data_json:
            input_data_json_list = self.parse_json_file(self.input_data_json)
            self.check_input_data_json(input_data_json_list)
            for i, input_dict in enumerate(input_data_json_list):
                input_name = input_dict.get("name")
                input_shape = input_dict.get("shape")
                input_data_path = input_dict.get("path")
                if input_data_path is None:
                    input_data, data_type = self.generate_input_data_by_shape(input_name, input_shape)
                    input_data_path = os.path.join(self.input, "input_" + str(i) + ".bin")
                    input_data.tofile(input_data_path)
                    # update input data json
                    input_dict["data_type"] = str(data_type.__name__)
                    input_dict["path"] = input_data_path
                    with open(self.input_data_json, "w") as f:
                        json.dump(input_data_json_list, f, indent=4)
                else:
                    if os.path.basename(input_data_path).endswith(".bin"):
                        dtype = input_dict.get("data_type", "float32")
                        self.inputs_data[input_name] = np.fromfile(input_data_path, dtype=dtype).reshape(input_shape)
                        self.save_input_data_to_destination(input_data_path)
                    elif os.path.basename(input_data_path).endswith(".npy"):
                        self.inputs_data[input_name] = np.load(input_data_path)
                        self.save_input_data_to_destination(input_data_path)
        else:
            self.get_input_datas_not_by_json()

    def save_input_data_to_destination(self, input_data_path):
        file_name = os.path.basename(input_data_path)
        dest_file = os.path.join(self.input, file_name)
        shutil.copy(input_data_path, dest_file)
        os.chmod(input_data_path, 0o640)
        os.chmod(dest_file, 0o640)

        return file_name

    def get_input_datas_not_by_json(self):
        if self.input_shape is None:
            raise ValueError("Please enter the parameter input_shape")
        input_shape = self.split_input_shape(self.input_shape)
        if self.input_path:
            input_path = self.input_path.split(",")
            for input_file in input_path:
                if not os.path.isfile(input_file):
                    utils.logger.error("no such file exists: {}".format(input_file))
                    raise utils.AccuracyCompareException(utils.ACCURACY_COMPARISON_INVALID_PARAM_ERROR)
                # copy input_data into destination path
                file_name = self.save_input_data_to_destination(input_file)
                # convert .bin to numpy
                data_type = file_name.rsplit("_", 1)[-1].split(".")[0]
                input_name = file_name.rsplit("_", 1)[0]
                input_data = np.fromfile(input_file, dtype=data_type).reshape(input_shape.get(input_name))
                self.inputs_data[input_name] = input_data
        else:
            for input_name, shape_str in input_shape.items():
                input_data, data_type = self.generate_input_data_by_shape(input_name, shape_str)
                input_data.tofile(os.path.join(self.input, input_name + "_" + data_type.__name__ + ".bin"))

    def generate_input_data_by_shape(self, input_name, shape):
        inputs_dtype = self.get_model_inputs_dtype(self.model_path, self.serving, self.tag_set)
        data_type = inputs_dtype.get(input_name)
        input_data = np.random.random(size=shape).astype(data_type)
        self.inputs_data[input_name] = input_data

        return input_data, data_type

    def generate_dump_data(self):
        # adapt NPU
        npu_device.compat.enable_v1()
        # switch ge graph dump
        os.environ['DUMP_GE_GRAPH'] = '2'
        os.environ['DUMP_GRAPH_LEVEL'] = '3'
        os.environ['DUMP_GRAPH_PATH'] = self.model_json_path
        config_proto = tf.compat.v1.ConfigProto()
        custom_op = config_proto.graph_options.rewrite_options.custom_optimizers.add()
        custom_op.name = "NpuOptimizer"
        if self.custom_op_json_path is None:
            raise ValueError("Please enter the parameter --custom-op-json-path for tf npu dump")
        custom_op_parameter_dict = self.parse_json_file(self.custom_op_json_path)
        # switch dump
        custom_op.parameter_map["enable_dump"].b = True
        # set dump path
        custom_op.parameter_map["dump_path"].s = tf.compat.as_bytes(self.dump_data_npu)
        # set other custom op parameters
        for para_name, para_value in custom_op_parameter_dict.items():
            if para_value in ("True", "False"):
                custom_op.parameter_map[para_name].b = para_value
            else:
                custom_op.parameter_map[para_name].s = tf.compat.as_bytes(para_value)
        config_proto.graph_options.rewrite_options.remapping = RewriterConfig.OFF
        # sess run predict
        with tf.compat.v1.Session(config=config_proto) as sess:
            tag_set = {tf.compat.v1.saved_model.tag_constants.SERVING} if self.tag_set == "" else self.tag_set
            model = tf.compat.v1.saved_model.load(sess, tag_set, self.model_path)
            feed_dict = {
                sess.graph.get_tensor_by_name(input_name + ":0"): input_data
                for input_name, input_data in self.inputs_data.items()
            }
            output_tensors = []
            outputs_tensors_info = model.signature_def[self.serving].outputs
            output_op_names = []
            for output_tensor_info in outputs_tensors_info.values():
                output_op_names.append(output_tensor_info.name.split(':')[0])
            output_tensors.extend(sess.graph.get_operation_by_name(output_op_names[-1]).outputs)
            sess.run(output_tensors, feed_dict=feed_dict)
        utils.logger.info("Dump tf adapter data success, data saved in: %s", self.dump_data_npu)
        self.dump_data_npu = self._change_dump_data_path()
        graph_txt = self.get_graph_txt(self.model_json_path)
        output_json_path = atc_utils.convert_model_to_json(self.cann_path, graph_txt, self.output_path)

        return self.dump_data_npu, output_json_path

    def _change_dump_data_path(self):
        sub_dirs_with_files = []
        for sub_dir, _, files in os.walk(self.dump_data_npu):
            if files:
                sub_dirs_with_files.append(sub_dir)
        sorted_paths = sorted(sub_dirs_with_files, key=lambda x: int(x.split('/')[-3].split('_')[-1]))

        return sorted_paths[-1]

    def _create_dir(self):
        utils.create_directory(self.input)
        utils.create_directory(self.dump_data_npu)
        utils.create_directory(self.model_json_path)
