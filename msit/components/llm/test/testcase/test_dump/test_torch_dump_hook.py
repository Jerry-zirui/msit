# Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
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
import shutil
from glob import glob

import torch
from torch import nn

from msit_llm import DumpConfig
from msit_llm import register_hook

from components.llm.msit_llm.common.constant import GLOBAL_AIT_DUMP_PATH
from components.llm.msit_llm.common.constant import get_ait_dump_path


MODEL_NAME_LIST = ["root", "root.ln"]
DUMP_PATH = f"./{GLOBAL_AIT_DUMP_PATH}"


class SampleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(4)

    def forward(self, x):
        y = self.ln(x)
        z = y + y
        return z


def test_hook_when_tp_default_then_save_inputs():
    model = SampleModel()
    dump_config = DumpConfig(dump_path=DUMP_PATH, analyze=True)
    csv_path = get_ait_dump_path()
    register_hook(model, dump_config)
    x = torch.randn(4, 4)
    model(x)
    output_path_prefix = glob(os.path.join(DUMP_PATH, "*", "torch_tensors"))[0]
    output_csv_path = os.path.join(DUMP_PATH, csv_path, "tensor_analyze.csv")
    for name in MODEL_NAME_LIST:
        except_input_path = os.path.join(output_path_prefix, "cpu_" + str(os.getpid()), "0", name, "input_0.pth")
        except_output_path = os.path.join(output_path_prefix, "cpu_" + str(os.getpid()), "0", name, "output.pth")
        assert os.path.exists(except_input_path)
        assert os.path.exists(except_output_path)
    topo_path = os.path.join(output_path_prefix, "cpu_" + str(os.getpid()), "model_tree.json")
    assert os.path.exists(topo_path)
    assert os.path.exists(output_csv_path)
        
    if os.path.exists(DUMP_PATH):
        shutil.rmtree(DUMP_PATH)
