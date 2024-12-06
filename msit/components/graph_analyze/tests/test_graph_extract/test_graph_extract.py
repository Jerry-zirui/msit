import os
import sys
import copy
from collections import deque, Counter
from argparse import Namespace

from onnx import ModelProto, GraphProto
import unittest
from unittest.mock import MagicMock, patch, call

# Mocking the required modules and classes
sys.modules['onnx'] = MagicMock()
sys.modules['google.protobuf.text_format'] = MagicMock()
sys.modules['components.utils.log'] = MagicMock()
sys.modules['components.utils.file_open_check'] = MagicMock()

from msit_graph.graph_extract.graph_extract import GraphAnalyze, GraphSummary

class TestGraphAnalyze(unittest.TestCase):

    def setUp(self):
        # Mocking the logger and other necessary parts
        self.logger_mock = MagicMock()
        global logger
        logger = self.logger_mock

        # Mocking the onnx and text_format modules
        self.onnx_mock = sys.modules['onnx']
        self.text_format_mock = sys.modules['google.protobuf.text_format']

        # Mocking the ms_open function
        self.ms_open_mock = MagicMock()
        sys.modules['components.utils.file_open_check'].ms_open = self.ms_open_mock

        # Setting up constants
        GraphAnalyze.LOOKUP_FORWARD = 1
        GraphAnalyze.LOOKUP_BACKWARD = 2
        GraphAnalyze.LOOKUP_ALL = 3

    def test__append_file_name_suffix_given_path_without_extension_when_valid_then_correct_suffix_added(self):
        result = GraphAnalyze._append_file_name_suffix("path/to/file", "suffix")
        self.assertEqual(result, "path/to/file_suffix")

    def test__append_file_name_suffix_given_path_with_extension_when_valid_then_correct_suffix_added(self):
        result = GraphAnalyze._append_file_name_suffix("path/to/file.txt", "suffix")
        self.assertEqual(result, "path/to/file_suffix.txt")

    def test__get_node_name_given_tensor_name_with_carrot_when_valid_then_correct_name_returned(self):
        result = GraphAnalyze._get_node_name("^node_name")
        self.assertEqual(result, "node_name")

    def test__get_node_name_given_tensor_name_with_colon_when_valid_then_correct_name_returned(self):
        result = GraphAnalyze._get_node_name("node_name:1")
        self.assertEqual(result, "node_name")

    def test__get_node_name_given_tensor_name_without_special_chars_when_valid_then_correct_name_returned(self):
        result = GraphAnalyze._get_node_name("node_name")
        self.assertEqual(result, "node_name")

    def test__get_node_index_and_name_given_tensor_name_with_carrot_when_valid_then_correct_tuple_returned(self):
        result = GraphAnalyze._get_node_index_and_name("^node_name")
        self.assertEqual(result, (0, "node_name"))

    def test__get_node_index_and_name_given_tensor_name_with_colon_when_valid_then_correct_tuple_returned(self):
        result = GraphAnalyze._get_node_index_and_name("node_name:1")
        self.assertEqual(result, (1, "node_name"))

    def test__get_node_index_and_name_given_tensor_name_without_colon_when_invalid_then_raises_value_error(self):
        with self.assertRaises(ValueError) as context:
            GraphAnalyze._get_node_index_and_name("node_name")
        self.assertIn("Invalid tensor name format: node_name", str(context.exception))

    def test__get_node_index_and_name_given_tensor_name_with_non_integer_index_when_invalid_then_raises_value_error(self):
        with self.assertRaises(ValueError) as context:
            GraphAnalyze._get_node_index_and_name("node_name:abc")
        self.assertIn("Index part of tensor name node_name:abc is not an integer", str(context.exception))

    def test__nodes_to_gs_given_nodes_when_valid_then_populates_graph_summary_correctly(self):
        node1 = MagicMock(name="trans_TransData_0:0", input=["Reshape_5:0"], output=["trans_TransData_0:0"], op_type="ge:TransData")
        node2 = MagicMock(name="MatMul_1/v2:0", input=["trans_TransData_0:0", "_sub_682_unknow_Data_1719:0", "", ""], output=["MatMul_1/v2:0"], op_type="ge:MatMulV3")
        node3 = MagicMock(name="trans_TransData_2:0", input=["MatMul_1/v2:0"], output=["trans_TransData_2:0"], op_type="ge:TransData")
        node4 = MagicMock(name="Reshape_6:0", input=["trans_TransData_2:0", "_sub_682_unknow_Data_1716:0"], output=["Reshape_6:0"], op_type="ge:Reshape")
        
        nodes = [node1, node2, node3, node4]
        gs = GraphSummary()
        
        # Mock _get_node_name and _get_node_index_and_name methods
        GraphAnalyze._get_node_name = lambda x: x.split(':')[0] if ':' in x else x
        GraphAnalyze._get_node_index_and_name = lambda x: (-1, x.split(':')[0]) if ':' in x else (0, x)
        
        seq = GraphAnalyze._nodes_to_gs(nodes, gs, 0)
        self.assertEqual(seq, 4)
        
        # Verify names_to_node
        self.assertEqual(gs.names_to_node["trans_TransData_0"].name, "trans_TransData_0:0")
        self.assertEqual(gs.names_to_node["MatMul_1/v2"].name, "MatMul_1/v2:0")
        self.assertEqual(gs.names_to_node["trans_TransData_2"].name, "trans_TransData_2:0")
        self.assertEqual(gs.names_to_node["Reshape_6"].name, "Reshape_6:0")
        
        # Verify names_to_data_input_names and names_to_ctrl_input_names
        self.assertEqual(gs.names_to_data_input_names["trans_TransData_0"], ["Reshape_5"])
        self.assertEqual(gs.names_to_data_input_names["MatMul_1/v2"], ["trans_TransData_0", "_sub_682_unknow_Data_1719"])
        self.assertEqual(gs.names_to_data_input_names["trans_TransData_2"], ["MatMul_1/v2"])
        self.assertEqual(gs.names_to_data_input_names["Reshape_6"], ["trans_TransData_2", "_sub_682_unknow_Data_1716"])
        
        self.assertEqual(gs.names_to_ctrl_input_names["trans_TransData_0"], [])
        self.assertEqual(gs.names_to_ctrl_input_names["MatMul_1/v2"], [])
        self.assertEqual(gs.names_to_ctrl_input_names["trans_TransData_2"], [])
        self.assertEqual(gs.names_to_ctrl_input_names["Reshape_6"], [])
        
        # Verify names_to_input_names
        self.assertEqual(gs.names_to_input_names["trans_TransData_0"], ["Reshape_5"])
        self.assertEqual(gs.names_to_input_names["MatMul_1/v2"], ["trans_TransData_0", "_sub_682_unknow_Data_1719"])
        self.assertEqual(gs.names_to_input_names["trans_TransData_2"], ["MatMul_1/v2"])
        self.assertEqual(gs.names_to_input_names["Reshape_6"], ["trans_TransData_2", "_sub_682_unknow_Data_1716"])
        
        # Verify names_to_output_names
        self.assertEqual(gs.names_to_output_names["Reshape_5"], ["trans_TransData_0"])
        self.assertEqual(gs.names_to_output_names["trans_TransData_0"], ["MatMul_1/v2"])
        self.assertEqual(gs.names_to_output_names["_sub_682_unknow_Data_1719"], ["MatMul_1/v2"])
        self.assertEqual(gs.names_to_output_names["MatMul_1/v2"], ["trans_TransData_2"])
        self.assertEqual(gs.names_to_output_names["trans_TransData_2"], ["Reshape_6"])
        self.assertEqual(gs.names_to_output_names["_sub_682_unknow_Data_1716"], ["Reshape_6"])
        self.assertEqual(gs.names_to_output_names["trans_TransData_0"], ["MatMul_1/v2"])
        self.assertEqual(gs.names_to_output_names["MatMul_1/v2"], ["trans_TransData_2"])
        self.assertEqual(gs.names_to_output_names["trans_TransData_2"], ["Reshape_6"])
        self.assertEqual(gs.names_to_output_names["Reshape_6"], [])
        
        # Verify names_to_seq_num
        self.assertEqual(gs.names_to_seq_num["trans_TransData_0"], 0)
        self.assertEqual(gs.names_to_seq_num["MatMul_1/v2"], 1)
        self.assertEqual(gs.names_to_seq_num["trans_TransData_2"], 2)
        self.assertEqual(gs.names_to_seq_num["Reshape_6"], 3)

    def test__build_graph_summary_given_graph_def_when_valid_then_returns_correct_graph_summary(self):
        node1 = MagicMock(name="trans_TransData_0:0", input=["Reshape_5:0"], output=["trans_TransData_0:0"], op_type="ge:TransData")
        node2 = MagicMock(name="MatMul_1/v2:0", input=["trans_TransData_0:0", "_sub_682_unknow_Data_1719:0", "", ""], output=["MatMul_1/v2:0"], op_type="ge:MatMulV3")
        node3 = MagicMock(name="trans_TransData_2:0", input=["MatMul_1/v2:0"], output=["trans_TransData_2:0"], op_type="ge:TransData")
        node4 = MagicMock(name="Reshape_6:0", input=["trans_TransData_2:0", "_sub_682_unknow_Data_1716:0"], output=["Reshape_6:0"], op_type="ge:Reshape")
        graph_def_mock = MagicMock(node=[node1, node2, node3, node4])
        gs = GraphAnalyze._build_graph_summary(graph_def_mock)
        self.assertIsNotNone(gs)
        self.assertEqual(len(gs.names_to_node), 4)
        self.assertEqual(gs.names_to_data_input_names["trans_TransData_0"], ["Reshape_5"])
        self.assertEqual(gs.names_to_data_input_names["MatMul_1/v2"], ["trans_TransData_0", "_sub_682_unknow_Data_1719"])
        self.assertEqual(gs.names_to_data_input_names["trans_TransData_2"], ["MatMul_1/v2"])
        self.assertEqual(gs.names_to_data_input_names["Reshape_6"], ["trans_TransData_2", "_sub_682_unknow_Data_1716"])


    def test__lookup_dump_nodes_given_forward_lookup_when_valid_then_correct_nodes_returned(self):
        args = Namespace(stop_name=None, stop_type=None, layer_number=10, stop_leaves_count=0)
        gs = GraphSummary()
        start_node_names = ["node1"]
        lookup_directions = GraphAnalyze.LOOKUP_FORWARD

        node1 = MagicMock(name="node1", input=[], output=["node2"], op_type="ge:Op1")
        node2 = MagicMock(name="node2", input=["node1"], output=[], op_type="ge:Op2")

        gs.names_to_node = {"node1": node1, "node2": node2}
        gs.names_to_output_names = {"node1": ["node2"]}
        gs.names_to_input_names = {"node2": ["node1"]}

        result = GraphAnalyze._lookup_dump_nodes(args, gs, start_node_names, lookup_directions)
        self.assertEqual(result, {"node1", "node2"})

    def test__lookup_dump_nodes_given_backward_lookup_when_valid_then_correct_nodes_returned(self):
        args = Namespace(stop_name=None, stop_type=None, layer_number=10, stop_leaves_count=0)
        gs = GraphSummary()
        start_node_names = ["node2"]
        lookup_directions = GraphAnalyze.LOOKUP_BACKWARD

        node1 = MagicMock(name="node1", input=[], output=["node2"], op_type="ge:Op1")
        node2 = MagicMock(name="node2", input=["node1"], output=[], op_type="ge:Op2")

        gs.names_to_node = {"node1": node1, "node2": node2}
        gs.names_to_output_names = {"node1": ["node2"]}
        gs.names_to_input_names = {"node2": ["node1"]}

        result = GraphAnalyze._lookup_dump_nodes(args, gs, start_node_names, lookup_directions)
        self.assertEqual(result, {"node1", "node2"})

    def test__lookup_dump_nodes_given_stop_name_when_valid_then_stops_at_correct_node(self):
        args = Namespace(stop_name=["node2"], stop_type=None, layer_number=10, stop_leaves_count=0)
        gs = GraphSummary()
        start_node_names = ["node1"]
        lookup_directions = GraphAnalyze.LOOKUP_FORWARD

        node1 = MagicMock(name="node1", input=[], output=["node2"], op_type="ge:Op1")
        node2 = MagicMock(name="node2", input=["node1"], output=[], op_type="ge:Op2")

        gs.names_to_node = {"node1": node1, "node2": node2}
        gs.names_to_output_names = {"node1": ["node2"]}
        gs.names_to_input_names = {"node2": ["node1"]}

        result = GraphAnalyze._lookup_dump_nodes(args, gs, start_node_names, lookup_directions)
        self.assertEqual(result, {"node1"})

    def test__lookup_dump_nodes_given_stop_type_when_valid_then_stops_at_correct_op_type(self):
        args = Namespace(stop_name=None, stop_type=["ge:Op2"], layer_number=10, stop_leaves_count=0)
        gs = GraphSummary()
        start_node_names = ["node1"]
        lookup_directions = GraphAnalyze.LOOKUP_FORWARD

        node1 = MagicMock(name="node1", input=[], output=["node2"], op_type="ge:Op1")
        node2 = MagicMock(name="node2", input=["node1"], output=[], op_type="ge:Op2")

        gs.names_to_node = {"node1": node1, "node2": node2}
        gs.names_to_output_names = {"node1": ["node2"]}
        gs.names_to_input_names = {"node2": ["node1"]}

        result = GraphAnalyze._lookup_dump_nodes(args, gs, start_node_names, lookup_directions)
        self.assertEqual(result, {"node1"})

    def test__generate_graph_given_backbone_names_when_valid_then_generates_correct_subgraph(self):
        gs = GraphSummary()
        backbone_names = ["node1", "node2"]
        output_path = "path/to/output.pbtxt"
        without_leaves = False
    
        node1 = MagicMock(name="node1", input=[], output=["node2"], op_type="ge:Op1")
        node2 = MagicMock(name="node2", input=["node1"], output=[], op_type="ge:Op2")
    
        node1.name = "node1"
        node2.name = "node2"
    
        gs.names_to_node = {"node1": node1, "node2": node2}
        gs.names_to_output_names = {"node1": ["node2"]}
        gs.names_to_input_names = {"node2": ["node1"]}
        gs.names_to_seq_num = {"node1": 0, "node2": 1}
    
        GraphAnalyze._save_graph_def = MagicMock()
    
        GraphAnalyze._generate_graph(gs, backbone_names, output_path, without_leaves)
    
        GraphAnalyze._save_graph_def.assert_called_once()

    #def test__find_nodes_between_start_and_end_given_valid_start_and_end_names_when_valid_then_returns_correct_nodes(self)

    #def test__find_nodes_by_prefixes_given_valid_prefixes_when_valid_then_returns_correct_nodes

    def test_extract_sub_graph_given_valid_args_when_valid_then_generates_correct_subgraph(self):
        args = Namespace(input="path/to/input.pbtxt", output=None, start_node=["node1"], end_node=["node3"],
                         name_prefix=["node"], without_leaves=False)
        gs = GraphSummary()
        input_path = "path/to/input.pbtxt"
        output_path = "path/to/input_sub.pbtxt"

        node1 = MagicMock(name="node1", input=[], output=["node2"], op_type="ge:Op1")
        node2 = MagicMock(name="node2", input=["node1"], output=["node3"], op_type="ge:Op2")
        node3 = MagicMock(name="node3", input=["node2"], output=[], op_type="ge:Op3")

        gs.names_to_node = {"node1": node1, "node2": node2, "node3": node3}
        gs.names_to_output_names = {"node1": ["node2"], "node2": ["node3"]}
        gs.names_to_input_names = {"node2": ["node1"], "node3": ["node2"]}

        graph_def_mock = MagicMock(node=[node1, node2, node3])
        GraphAnalyze.load_graph_def_from_pbtxt = MagicMock(return_value=graph_def_mock)
        GraphAnalyze._build_graph_summary = MagicMock(return_value=gs)
        GraphAnalyze._find_nodes_by_start_names = MagicMock(return_value={"node1", "node2"})
        GraphAnalyze._find_nodes_between_start_and_end = MagicMock(return_value={"node2", "node3"})
        GraphAnalyze._find_nodes_by_prefixes = MagicMock(return_value={"node1", "node2"})
        GraphAnalyze._generate_graph = MagicMock()

        result = GraphAnalyze.extract_sub_graph(args)

        self.assertEqual(result, 0)
        GraphAnalyze._generate_graph.assert_called_once_with(gs, {"node1", "node2", "node3"}, output_path, False)

    @patch('msit_graph.graph_extract.graph_extract.GraphAnalyze.load_graph_def_from_pbtxt')
    @patch('msit_graph.graph_extract.graph_extract.open')
    def test__process_file_given_valid_graph_when_valid_then_processes_correctly(self, open_mock, load_graph_def_mock):
        input_path = "path/to/input.pbtxt"
        output_path = "path/to/output.pbtxt"

        node1 = MagicMock(name="node1", input=[], output=["node2"], op_type="ge:Op1")
        node2 = MagicMock(name="node2", input=["node1"], output=[], op_type="ge:Op2")
        node3 = MagicMock(name="node3", input=[], output=[], op_type="ge:Const")

        graph_def_mock = MagicMock(node=[node1, node2, node3])
        load_graph_def_mock.return_value = graph_def_mock

        GraphAnalyze._process_file(input_path, output_path)

        expected_log_calls = [
            call("\t total node = 3"),
            call("save to path/to/output.pbtxt"),
            call("total node = 2")
        ]
        self.logger_mock.info.assert_has_calls(expected_log_calls, any_order=True)

        open_mock.assert_called_once_with(output_path, 'w')

