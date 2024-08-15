# Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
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
import os
import json
from msquickcmp.common.args_check import (check_input_path_legality, check_dict_kind_string)

CANN_PATH = os.environ.get('ASCEND_TOOLKIT_HOME', "/usr/local/Ascend/ascend-toolkit/latest")


class CmpArgsAdapter:
    def __init__(self,
                 gold_model,
                 om_model,
                 weight_path="",
                 input_data_path="",
                 cann_path=CANN_PATH,
                 out_path="./",
                 input_shape="",
                 device="0",
                 output_size="",
                 output_nodes="",
                 advisor=False,
                 dym_shape_range="",
                 dump=True,
                 bin2npy=False,
                 custom_op="",
                 locat=False,
                 onnx_fusion_switch=True,
                 single_op=False,
                 fusion_switch_file="",
                 max_cmp_size=0,
                 quant_fusion_rule_file=""
                 ):
        input_data_path, input_shape = self.convert_json(input_data_path, input_shape)

        self.model_path = gold_model
        self.offline_model_path = om_model
        self.weight_path = weight_path
        self.input_path = input_data_path
        self.cann_path = cann_path
        self.out_path = out_path
        self.input_shape = input_shape
        self.device = device
        self.output_size = output_size
        self.output_nodes = output_nodes
        self.advisor = advisor
        self.dym_shape_range = dym_shape_range
        self.dump = dump
        self.bin2npy = bin2npy
        self.custom_op = custom_op
        self.locat = locat
        self.onnx_fusion_switch = onnx_fusion_switch
        self.fusion_switch_file = fusion_switch_file
        self.single_op = single_op
        self.max_cmp_size = max_cmp_size
        self.quant_fusion_rule_file = quant_fusion_rule_file

    @staticmethod
    def convert_json(input_path:str, input_shape:str):
        if input_path.endswith(".json") and os.path.exists(input_path):
            with open(input_path, "rt") as ff:
                content = json.loads(ff.read(100 * 1000))
                
            input_path = ""
            for item in content:
                item_name = item.get("name")
                item_shape = item.get("shape")
                item_input_path = item.get("input")
                if item_name is not None and item_shape is not None:
                    input_shape = input_shape + f";{item_name}:{item_shape}"
                if input_path is not None:
                    input_path = input_path + f",{item_input_path}"
        
            input_path = input_path.lstrip(",")
            input_shape = input_shape.lstrip(";")
            
            print(input_path, input_shape)
            check_input_path_legality(input_path)
            check_dict_kind_string(input_shape)

        return input_path, input_shape