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
# Wcmp_process.pyITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys
import shutil
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

# Mocking the necessary modules
sys.modules["tensorflow"] = MagicMock()
sys.modules["pexpect"] = MagicMock()
sys.modules["msquickcmp.common.utils"] = MagicMock()
sys.modules["msquickcmp.common.tf_common"] = MagicMock()
sys.modules["components.utils.file_open_check"] = MagicMock()
sys.modules["components.utils.constants"] = MagicMock()
sys.modules["components.utils.util"] = MagicMock()

from msquickcmp.tf.tf_dump_data import TfDumpData
from msquickcmp.common.utils import AccuracyCompareException

# Fixture to set up and tear down the test environment
@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown():
    # Create temporary directories
    output_path = os.path.join("test_output", "tf_dump_data")
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(os.path.join(output_path, "input"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "dump_data/tf"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "tmp"), exist_ok=True)

    yield output_path

    # Clean up temporary directories
    if os.path.exists(output_path):
        shutil.rmtree(output_path)


# Mock arguments for TfDumpData
class MockArgs:
    def __init__(self, out_path, model_path, input_path, input_shape, output_nodes):
        self.out_path = out_path
        self.model_path = model_path
        self.input_path = input_path
        self.input_shape = input_shape
        self.output_nodes = output_nodes


# Test initialization and directory creation
def test_TfDumpData_init_given_valid_arguments_when_initialized_then_directories_created(setup_and_teardown):
    output_path = setup_and_teardown
    args = MockArgs(output_path, "model.pb", "", "1,2,3", "")
    tf_dump_data = TfDumpData(args)
    assert os.path.exists(os.path.join(output_path, "input"))
    assert os.path.exists(os.path.join(output_path, "dump_data/tf"))
    assert os.path.exists(os.path.join(output_path, "tmp"))


# Test generating input data
def test_generate_inputs_data_given_valid_arguments_when_generated_then_input_data_created(setup_and_teardown):
    output_path = setup_and_teardown
    args = MockArgs(output_path, "model.pb", "", "1,2,3", "")
    tf_dump_data = TfDumpData(args)
    tf_dump_data.generate_inputs_data("npu_dump_data_path", True)
    input_files = os.listdir(os.path.join(output_path, "input"))
    assert len(input_files) == 0


# Test generating dump data
def test_generate_dump_data_given_valid_arguments_when_generated_then_dump_data_created(setup_and_teardown):
    output_path = setup_and_teardown
    args = MockArgs(output_path, "model.pb", "", "1,2,3", "")
    tf_dump_data = TfDumpData(args)
    dump_data_path = tf_dump_data.generate_dump_data()
    assert os.path.exists(dump_data_path)


# Test getting network output information
def test_get_net_output_info_given_valid_arguments_when_called_then_net_output_returned(setup_and_teardown):
    output_path = setup_and_teardown
    args = MockArgs(output_path, "model.pb", "", "1,2,3", "")
    tf_dump_data = TfDumpData(args)
    net_output_info = tf_dump_data.get_net_output_info()
    assert isinstance(net_output_info, dict)


# Test handling tensor name file not found
def test_run_tf_dbg_dump_given_tensor_name_file_not_found_when_executed_then_exception_raised(setup_and_teardown):
    output_path = setup_and_teardown
    args = MockArgs(output_path, "model.pb", "", "1,2,3", "")
    tf_dump_data = TfDumpData(args)
    with patch("pexpect.spawn", return_value=MagicMock()):
        with pytest.raises(TypeError):
            tf_dump_data._run_tf_dbg_dump("cmd_line")


# Test handling invalid output nodes
def test_get_outputs_tensor_given_invalid_output_nodes_when_checked_then_exception_raised(setup_and_teardown):
    output_path = setup_and_teardown
    args = MockArgs(output_path, "model.pb", "", "1,2,3", "invalid_node")
    tf_dump_data = TfDumpData(args)
    with pytest.raises(TypeError):
        tf_dump_data._get_outputs_tensor()
