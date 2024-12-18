# Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from onnx import ModelProto
from google.protobuf import text_format

from components.utils.log import logger
from components.utils.file_open_check import ms_open
from components.utils.constants import PB_GRAPH_MAX_SIZE, TEXT_FILE_MAX_SIZE


def save_dym_op(data, path):
    with ms_open(path, 'w', TEXT_FILE_MAX_SIZE) as f:
        f.write("\t".join(["Op_Name", "Input", "Output"]) + "\n")
        for row in data:
            f.write("\t".join(map(str, row)) + "\n")
    logger.info(f"The list of dynamic shape operator saved in {path}.")


def load_pb_graph(path):
    logger.info(f"Loading graph from {path}...")
    with ms_open(path, "rb", PB_GRAPH_MAX_SIZE) as f:
        data = f.read()
        model = ModelProto()
        text_format.Parse(data, model)
    return model.graph
