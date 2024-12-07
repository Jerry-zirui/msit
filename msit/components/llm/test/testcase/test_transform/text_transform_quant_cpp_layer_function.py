import pytest
from msit_llm.transform.float_atb_to_quant_atb.transform_quant_cpp_layer_function import TransformQuantCppLayerFunction

# 模拟依赖项
class MockToken:
    def __init__(self, spelling):
        self.spelling = spelling
        self.extent = MockExtent()

class MockExtent:
    def __init__(self):
        self.start = MockPosition()
        self.end = MockPosition()

class MockPosition:
    def __init__(self):
        self.offset = 0

@pytest.fixture(scope="module", autouse=True)
def mock_dependencies(monkeypatch):
    monkeypatch.setattr("clang.cindex.CursorKind", MockToken)
    monkeypatch.setattr("clang.cindex.Index", MockIndex())
    monkeypatch.setattr("msit_llm.common.utils.load_file_to_read_common_check", lambda x: x)
    monkeypatch.setattr("components.utils.file_open_check.ms_open", lambda x, mode, max_size: open(x, mode))

def test_transform_quant_cpp_layer_function_given_valid_contents_when_init_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    assert transform_quant is not None
    assert transform_quant.contents == contents
    assert transform_quant.cursor == cursor
    assert transform_quant.in_tensor_added == in_tensor_added

def test_transform_quant_cpp_layer_function_given_valid_contents_when_call_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    updates = transform_quant()
    assert updates is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_get_atb_nodes_and_parameters_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    atb_node_params, atb_param_nodes = transform_quant.get_atb_nodes_and_parameters()
    assert atb_node_params is not None
    assert atb_param_nodes is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_get_atb_parameters_type_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    atb_param_types = transform_quant.get_atb_parameters_type()
    assert atb_param_types is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_groupby_param_type_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    param_groups = transform_quant.groupby_param_type()
    assert param_groups is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_get_all_norm_nodes_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    norm_nodes = transform_quant.get_all_norm_nodes()
    assert norm_nodes is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_is_mlp_norm_node_using_attn_norm_param_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    result = transform_quant.is_mlp_norm_node_using_attn_norm_param()
    assert result is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_seek_till_node_operation_line_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    insert_start, insert_end, cur_id = transform_quant.seek_till_node_operation_line(0, "test")
    assert insert_start is not None
    assert insert_end is not None
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_seek_till_name_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.seek_till_name(0, "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_seek_till_previous_semicolon_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.seek_till_previous_semicolon(0)
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_insert_contents_for_attention_norm_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    insert_contents = transform_quant.insert_contents_for_attention_norm("test")
    assert insert_contents is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_insert_contents_for_mlp_norm_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    insert_contents = transform_quant.insert_contents_for_mlp_norm("test", "test")
    assert insert_contents is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_insert_contents_for_mlp_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    insert_contents = transform_quant.insert_contents_for_mlp("test")
    assert insert_contents is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_insert_contents_for_qkv_linear_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    insert_contents = transform_quant.insert_contents_for_qkv_linear("test")
    assert insert_contents is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_insert_contents_for_output_linear_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    insert_contents = transform_quant.insert_contents_for_output_linear("test")
    assert insert_contents is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_intensor_id_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.update_intensor_id(0, "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_for_attention_norm_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.update_for_attention_norm(0, "test", "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_for_mlp_norm_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.update_for_mlp_norm(0, "test", "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_for_mlp_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.update_for_mlp(0, "test", "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_for_sparse_linear_param_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    transform_quant.update_for_sparse_linear_param(0)
    assert len(transform_quant.updates) > 0

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_for_qkv_linear_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.update_for_qkv_linear(0, "test", "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_for_separate_qkv_linear_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.update_for_separate_qkv_linear(0, "test", "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_update_for_output_linear_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    cur_id = transform_quant.update_for_output_linear(0, "test", "test")
    assert cur_id is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_is_mlp_norm_node_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    result = transform_quant.is_mlp_norm_node(0)
    assert result is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_is_output_linear_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    result = transform_quant.is_output_linear("test", "test")
    assert result is not None

def test_transform_quant_cpp_layer_function_given_valid_contents_when_is_separate_qkv_node_operation_then_success():
    contents = "test content"
    cursor = MockToken("test")
    in_tensor_added = ["IN_QKV"]
    transform_quant = TransformQuantCppLayerFunction(contents, cursor, in_tensor_added)
    result = transform_quant.is_separate_qkv_node_operation("test", 0)
    assert result is not None