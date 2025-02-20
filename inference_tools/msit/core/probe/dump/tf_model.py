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

from glob import glob

from msit.common.dirs import DirPool
from msit.common.ascend import cann_tools
from msit.utils.log import logger
from msit.utils.dependencies import dependent
from msit.utils.exceptions import MsitException
from msit.utils.io import load_saved_model_for_npu
from msit.utils.constants import PathConst, MsgConst
from msit.utils.toolkits import join_path, get_name_and_ext
from msit.core.probe.base import OfflineModelActuator, WriterDump

pons = dependent.get_tensorflow()
if None not in pons:
    tf, RewriterConfig = pons


def tf_shape_to_list(tensor_shape):
    shape_list = []
    for dim in tensor_shape.dim:
        if dim.size == -1:
            shape_list.append(None)
        else:
            shape_list.append(dim.size)
    return shape_list


class SavedModelActuatorNPU(OfflineModelActuator):
    def __init__(self, model_path, input_shape=..., input_path="", **kwargs):
        super().__init__(model_path, input_shape, input_path, **kwargs)
        self.model_path = model_path
        self.kwargs = kwargs
        self.dump_mode = self.kwargs.get("dump_mode")
        self.fusion_switch_file = kwargs.get("fsf")
        self.saved_model_tag = kwargs.get("tag")
        self.saved_model_signature = kwargs.get("sign")

    @staticmethod
    def _get_tensor_name(name: str):
        return name.split(":")[0]

    def get_input_tensor_info(self):
        inputs_tensor_info = []
        for input_tensor in self._get_signature_def().inputs.values():
            tensor_name = self._get_tensor_name(input_tensor.name)
            tensor_dtype, tensor_shape = input_tensor.dtype, input_tensor.tensor_shape
            tensor_shape_info = self.process_tensor_shape(tensor_name, tf.dtypes.as_dtype(tensor_dtype), \
                                                          tf_shape_to_list(tensor_shape))
            inputs_tensor_info.extend(tensor_shape_info)
        logger.info(f"Model input tensor info: {inputs_tensor_info}.")
        return inputs_tensor_info

    def load_saved_model(self):
        npu_device = dependent.get("npu_device")
        npu_device.compat.enable_v1()
        config_proto = tf.compat.v1.ConfigProto()
        custom_op = config_proto.graph_options.rewrite_options.custom_optimizers.add()
        custom_op.name = "NpuOptimizer"
        custom_op.parameter_map["enable_dump"].b = True
        custom_op.parameter_map["dump_path"].s = tf.compat.as_bytes(DirPool.get_rank_dir())
        custom_op.parameter_map["dump_step"].s = tf.compat.as_bytes("0")
        custom_op.parameter_map["dump_mode"].s = tf.compat.as_bytes(self.dump_mode)
        if self.fusion_switch_file:
            logger.info(f"Fusion switch settings read from {self.fusion_switch_file}.")
            custom_op.parameter_map["fusion_switch_file"].s = tf.compat.as_bytes(self.fusion_switch_file)
        config_proto.graph_options.rewrite_options.remapping = RewriterConfig.OFF
        self.sess, self.saved_model = load_saved_model_for_npu(self.model_path, self.saved_model_tag, config_proto)

    def run_model(self, input_map):
        output_op_names = []
        for output_tensor in self._get_signature_def().outputs.values():
            output_op_names.append(self._get_tensor_name(output_tensor.name))
        output_tensor = self.sess.graph.get_operation_by_name(output_op_names[-1]).outputs
        feed_dict = self._build_feed(input_map)
        output = self.sess.run(output_tensor, feed_dict=feed_dict)
        self.sess.close()
        logger.info(f"GE data is saved to the path: {DirPool.get_rank_dir()}.")
        return output

    def convert_txt2json(self):
        model_path = sorted(glob(join_path(DirPool.get_model_dir(), "*", "*_Build.txt")))
        if model_path:
            name, _ = get_name_and_ext(model_path[-1])
            cann_tools.model2json(model_path[-1], join_path(DirPool.get_model_dir(), name + PathConst.SUFFIX_JSON))
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "No TXT format graph file found in the TensorFlow framework.")

    def _build_feed(self, input_map: dict):
        feed_dict = {}
        for name, input_data in input_map.items():
            feed_dict[self.sess.graph.get_tensor_by_name(name + ":0")] = input_data
        return feed_dict

    def _get_signature_def(self):
        return self.saved_model.signature_def[self.saved_model_signature]
