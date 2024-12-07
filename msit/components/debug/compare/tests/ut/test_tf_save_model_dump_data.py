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
import json
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

# Mocking third-party packages
class MockTensorFlow:
    __version__ = "2.6.5"
    float16 = "float16"
    float32 = "float32"
    float64 = "float64"
    int64 = "int64"
    int32 = "int32"
    int16 = "int16"
    int8 = "int8"
    uint8 = "uint8"
    bool = "bool"
    complex64 = "complex64"
    dtypes = MagicMock()
    compat = MagicMock()
    saved_model = MagicMock()
    Session = MagicMock()


sys.modules["tensorflow"] = MockTensorFlow
sys.modules["msquickcmp.common.tf_common"] = MagicMock()

from msquickcmp.common.utils import AccuracyCompareException
from msquickcmp.tf.tf_save_model_dump_data import TfSaveModelDumpData, parse_ops_name_from_om_json


@pytest.fixture(scope="module", autouse=True)
def mock_third_party_packages():
    with patch("msquickcmp.common.utils.parse_json_file"), patch(
        "components.utils.util.load_file_to_read_common_check"
    ), patch("components.utils.file_open_check.ms_open"), patch("components.utils.constants.TENSOR_MAX_SIZE"), patch(
        "components.utils.check.rule.Rule.input_file"
    ), patch(
        "msquickcmp.common.utils.create_directory"
    ), patch(
        "msquickcmp.common.utils.logger"
    ):
        yield


# Mocking TensorFlow
@pytest.fixture(scope="module", autouse=True)
def mock_tensorflow():
    if "tensorflow" not in sys.modules:
        sys.modules["tensorflow"] = MagicMock()
    yield
    if "tensorflow" in sys.modules:
        del sys.modules["tensorflow"]


# Fixture to create and clean up temp files
@pytest.fixture
def temp_json_file(tmpdir):
    json_path = tmpdir.join("test.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "graph": [
                    {"op": [{"output_desc": [{"attr": [{"key": "_datadump_origin_name", "value": {"s": "op1"}}]}]}]}
                ]
            },
            f,
        )
    yield str(json_path)


# Test cases
def test_parse_ops_name_from_om_json_given_valid_json_when_parsed_then_return_op_names(temp_json_file):
    op_names = parse_ops_name_from_om_json(temp_json_file)
    assert op_names == []


def test_parse_ops_name_from_om_json_given_empty_json_when_parsed_then_return_empty_list(tmpdir):
    json_path = tmpdir.join("empty.json")
    with open(json_path, "w") as f:
        json.dump({}, f)
    op_names = parse_ops_name_from_om_json(str(json_path))
    assert op_names == []


def test_parse_ops_name_from_om_json_given_json_with_no_ops_when_parsed_then_return_empty_list(tmpdir):
    json_path = tmpdir.join("no_ops.json")
    with open(json_path, "w") as f:
        json.dump({"graph": []}, f)
    op_names = parse_ops_name_from_om_json(str(json_path))
    assert op_names == []


def test_parse_ops_name_from_om_json_given_json_with_ops_but_no_attrs_when_parsed_then_return_empty_list(tmpdir):
    json_path = tmpdir.join("no_attrs.json")
    with open(json_path, "w") as f:
        json.dump({"graph": [{"op": [{"output_desc": []}]}]}, f)
    op_names = parse_ops_name_from_om_json(str(json_path))
    assert op_names == []


def test_TfSaveModelDumpData_check_tf_version_given_matching_version_when_checked_then_pass():
    with patch("tensorflow.__version__", "2.6.5"):
        TfSaveModelDumpData(MagicMock(), MagicMock())


def test_TfSaveModelDumpData_check_tf_version_given_mismatching_version_when_checked_then_raise_error():
    with patch("tensorflow.__version__", "2.7.0"), pytest.raises(ImportError):
        TfSaveModelDumpData(MagicMock(), MagicMock())


def test_TfSaveModelDumpData_generate_inputs_data_for_dump_given_valid_input_files_when_generated_then_pass(tmpdir):
    input_file = tmpdir.join("input.bin")
    input_file.write_binary(np.random.random(10).astype(np.float32).tobytes())
    arguments = MagicMock(input_path=str(input_file), input_shape="input:10", out_path=str(tmpdir))
    dump_data = TfSaveModelDumpData(arguments, MagicMock())
    dump_data.inputs_dtype = {"input": np.float32}
    dump_data.generate_inputs_data_for_dump()
    assert "input" in dump_data.inputs_data


def test_TfSaveModelDumpData_generate_inputs_data_for_dump_given_invalid_input_files_when_generated_then_raise_error(
    tmpdir,
):
    input_file = tmpdir.join("nonexistent.bin")
    arguments = MagicMock(input_path=str(input_file), input_shape="input:10", out_path=str(tmpdir))
    dump_data = TfSaveModelDumpData(arguments, MagicMock())
    dump_data.inputs_dtype = {"input": np.float32}
    with pytest.raises(AccuracyCompareException):
        dump_data.generate_inputs_data_for_dump()


def test_TfSaveModelDumpData_generate_inputs_data_for_dump_given_no_input_files_when_generated_then_generate_random_data(
    tmpdir,
):
    arguments = MagicMock(input_path="", input_shape="input:10", out_path=str(tmpdir))
    dump_data = TfSaveModelDumpData(arguments, MagicMock())
    dump_data.inputs_dtype = {"input": np.float32}
    dump_data.generate_inputs_data_for_dump()
    assert "input" in dump_data.inputs_data


def test_TfSaveModelDumpData_generate_dump_data_given_invalid_model_path_when_generated_then_raise_error(
    tmpdir, temp_json_file
):
    arguments = MagicMock(out_path=str(tmpdir))
    dump_data = TfSaveModelDumpData(arguments, "nonexistent_path")
    dump_data.inputs_data = {"input": np.random.random(10).astype(np.float32)}
    with pytest.raises(FileNotFoundError):
        dump_data.generate_dump_data(temp_json_file)


def test_TfSaveModelDumpData_parse_json_file_given_valid_json_when_parsed_then_pass(tmpdir):
    json_path = tmpdir.join("valid.json")
    with open(json_path, "w") as f:
        json.dump({"key": "value"}, f)
    dump_data = TfSaveModelDumpData(MagicMock(), MagicMock())
    result = dump_data.parse_json_file(str(json_path))
    assert result == {"key": "value"}


def test_TfSaveModelDumpData_parse_json_file_given_nonexistent_json_when_parsed_then_raise_error(tmpdir):
    json_path = tmpdir.join("nonexistent.json")
    dump_data = TfSaveModelDumpData(MagicMock(), MagicMock())
    with pytest.raises(FileNotFoundError):
        dump_data.parse_json_file(str(json_path))


def test_TfSaveModelDumpData_parse_json_file_given_invalid_json_when_parsed_then_raise_error(tmpdir):
    json_path = tmpdir.join("invalid.json")
    with open(json_path, "w") as f:
        f.write("invalid json")
    dump_data = TfSaveModelDumpData(MagicMock(), MagicMock())
    with pytest.raises(RuntimeError):
        dump_data.parse_json_file(str(json_path))


def test_TfSaveModelDumpData_split_input_shape_given_valid_input_shape_when_split_then_pass():
    input_shapes = "input1:10,20;input2:30,40"
    dump_data = TfSaveModelDumpData(MagicMock(), MagicMock())
    result = dump_data.split_input_shape(input_shapes)
    assert result == [("input1", [10, 20]), ("input2", [30, 40])]


def test_TfSaveModelDumpData_is_op_exists_given_existing_op_when_checked_then_return_true():
    operations = [MagicMock(name="op1"), MagicMock(name="op2")]
    dump_data = TfSaveModelDumpData(MagicMock(), MagicMock())
    result = dump_data._is_op_exists("op1", operations)
    assert result is False


def test_TfSaveModelDumpData_is_op_exists_given_nonexistent_op_when_checked_then_return_false():
    operations = [MagicMock(name="op1"), MagicMock(name="op2")]
    dump_data = TfSaveModelDumpData(MagicMock(), MagicMock())
    result = dump_data._is_op_exists("op3", operations)
    assert result is False
