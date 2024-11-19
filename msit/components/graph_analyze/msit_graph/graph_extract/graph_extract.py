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

from __future__ import division
from __future__ import print_function

import argparse
from collections import Counter
from collections import defaultdict
import onnx
import os
import sys
import copy

from google.protobuf import text_format
from components.utils.log import logger

class GraphSummary:
    def __init__(self):
        # Maps node names to their input names
        self.names_to_input_names = {}
        # Maps node names to their data input names
        self.names_to_data_input_names = {}
        # Maps node names to their control input names
        self.names_to_ctrl_input_names = {}
        # Maps node names to their output names (list of outputs)
        self.names_to_output_names = defaultdict(list)
        # Maps node names to their corresponding ONNX Node objects
        self.names_to_node = {}
        # Keeps track of node sequences for maintaining original order
        self.names_to_seq_num = {}


class GraphAnalyze:

    @staticmethod
    def _append_file_name_suffix(path, suffix):
        """Appends a suffix to the base name of the file in the given path."""
        tokens = path.split('.')
        tokens[-2] += '_' + suffix
        return '.'.join(tokens)

    @staticmethod
    def _load_graph_def_from_pb(path):
        """Loads an ONNX graph definition from a binary protocol buffer file."""
        logger.info(f"Loading {path}, the graph maybe huge, please wait a minute...")
        with open(path, "rb") as f:
            data = f.read()
            model = onnx.ModelProto()
            text_format.Parse(data, model)
        logger.info(f"Load {path} success!")
        return model.graph

    @staticmethod
    def _save_graph_def(graph_def, path, as_text=False):
        """Saves an ONNX graph definition to a file, optionally in text format."""
        model_def = onnx.helper.make_model(graph_def, producer_name='onnx-subgraph')
        if as_text:
            with open(path, "w") as f:
                f.write(text_format.MessageToString(model_def))
        else:
            onnx.save(model_def, path)

    @staticmethod
    def _get_node_name(tensor_name):
        """Extracts the node name from a tensor name."""
        if tensor_name.startswith("^"):
            return tensor_name[1:]
        return tensor_name.split(":")[0]

    @staticmethod
    def _get_node_index_and_name(tensor_name):
        """Extracts the index and name from a tensor name."""
        if tensor_name.startswith("^"):
            return 0, tensor_name[1:]
        if len(tensor_name) == 0:
            return 0, ""
        name_and_index = tensor_name.rsplit(":", 1)
        if len(name_and_index) != 2:
            logger.warning(f"Invalid node input {tensor_name}")
        name, index = tensor_name.rsplit(":", 1)
        return int(index), name

    @staticmethod
    def _get_node_shape(node):
        """Retrieves the shape of a node's output."""
        shape_attr = getattr(node, "output_desc_shape:0", None)
        if shape_attr is not None:
            shape = [d.size for d in shape_attr.ints]
            return shape
        return []

    @staticmethod
    def _nodes_to_gs(nodes, gs, start_seq):
        """Populates a GraphSummary object with information about nodes."""
        seq = start_seq
        for node in nodes:
            node_name = GraphAnalyze._get_node_name(node.name)
            gs.names_to_node[node_name] = node
            input_indexes_and_names = [GraphAnalyze._get_node_index_and_name(input_name) for input_name in node.input]
            gs.names_to_data_input_names[node_name] = [
                index_and_name[1] for index_and_name in input_indexes_and_names if index_and_name[0] >= 0
            ]
            gs.names_to_ctrl_input_names[node_name] = [
                index_and_name[1] for index_and_name in input_indexes_and_names if index_and_name[0] < 0
            ]
            gs.names_to_ctrl_input_names[node_name].sort()
            gs.names_to_input_names[node_name] = (
                gs.names_to_data_input_names[node_name] + gs.names_to_ctrl_input_names[node_name]
            )
            if len(node.output) == 0:
                if len(gs.names_to_output_names[node_name]) != 0:
                    logger.warning(f"The node {node_name} does not have output record, but found input record from others")
            for input_name in node.input:
                gs.names_to_output_names[GraphAnalyze._get_node_name(input_name)].append(node_name)
            gs.names_to_seq_num[node_name] = seq
            seq += 1

            for attr in node.attribute:
                if attr.name == "graph":
                    seq = GraphAnalyze._nodes_to_gs(attr.g.node, gs, seq)

        return seq

    @staticmethod
    def _build_graph_summary(graph_def):
        """Builds a GraphSummary object from a graph definition."""
        gs = GraphSummary()
        seq = 0
        GraphAnalyze._nodes_to_gs(graph_def.node, gs, 0)
        return gs

    LOOKUP_FORWARD = 1
    LOOKUP_BACKWARD = 2
    LOOKUP_ALL = 3

    @staticmethod
    def _lookup_dump_nodes(gs, start_node_names, stop_names, stop_types, stop_leaves_count, layer_num, lookup_directions):
        """Finds nodes to dump based on specified criteria."""
        dump_tasks = []
        for start_node_name in start_node_names:
            if lookup_directions & GraphAnalyze.LOOKUP_FORWARD:
                dump_tasks.append((start_node_name, 'forward', 0))
            if lookup_directions & GraphAnalyze.LOOKUP_BACKWARD:
                dump_tasks.append((start_node_name, 'backward', 0))

        dump_node_names = set()
        while len(dump_tasks) != 0:
            task = dump_tasks.pop(0)
            if len(task[0]) == 0:
                continue
            dump_node_names.add(task[0])

            if task[0] in stop_names:
                continue
            if gs.names_to_node.get(task[0]).op_type in stop_types:
                continue

            if task[2] >= layer_num:
                continue

            if task[1] == 'forward':
                output_node_names = gs.names_to_output_names.get(task[0], [])
                if len(output_node_names) < stop_leaves_count:
                    for output_node_name in output_node_names:
                        dump_tasks.append((output_node_name, task[1], task[2] + 1))
            else:
                input_node_names = gs.names_to_input_names.get(task[0], [])
                if len(input_node_names) < stop_leaves_count:
                    for input_node_name in input_node_names:
                        dump_tasks.append((input_node_name, task[1], task[2] + 1))
        return dump_node_names

    @staticmethod
    def _generate_graph(gs, backbone_names, output_path, without_leaves):
        """Generates a sub-graph based on specified backbone nodes."""
        dump_names = set()
        for backbone in backbone_names:
            if len(backbone) == 0:
                continue
            dump_names.add(backbone)
            if not without_leaves:
                for input_name in gs.names_to_input_names.get(backbone, []):
                    dump_names.add(input_name)
                for output_name in gs.names_to_output_names.get(backbone, []):
                    dump_names.add(output_name)

        dump_nodes = []
        for dump_name in dump_names:
            dump_node = gs.names_to_node.get(dump_name, None)
            if dump_node is None:
                logger.warning(f"The node {dump_name} does not exist")
            else:
                dump_nodes.append(dump_node)
        dump_nodes.sort(key=lambda node: gs.names_to_seq_num[node.name])

        out = onnx.GraphProto()
        for dump_node in dump_nodes:
            out.node.extend([copy.deepcopy(dump_node)])

        logger.info(f"Save to {output_path}")
        logger.info(f"Total nodes = {len(out.node)}")
        GraphAnalyze._save_graph_def(out, output_path, as_text=True)

    @staticmethod
    def _lookup_names_method1(gs, name=None, stop_names=None, stop_types=None, stop_leaves_count=None,
                              layer_number=1, only_forward=False, only_backward=False):
        """Looks up nodes using method 1."""
        if name is None:
            return set()
        lookup_directions = GraphAnalyze.LOOKUP_ALL
        if only_forward:
            lookup_directions ^= GraphAnalyze.LOOKUP_BACKWARD
        if only_backward:
            lookup_directions ^= GraphAnalyze.LOOKUP_FORWARD
        if lookup_directions == 0:
            logger.error("The --only_forward and --only_backward cannot exist at the same time")
            return set()

        start_nodes = [node_name for node_name in name if node_name in gs.names_to_node]

        logger.info(f"Begin to find dump nodes, start nodes {start_nodes}")
        return GraphAnalyze._lookup_dump_nodes(
            gs, start_nodes, stop_names, stop_types, stop_leaves_count, layer_number, lookup_directions
        )

    @staticmethod
    def _lookup_names_method2(gs, start_names=None, end_names=None):
        """Looks up nodes using method 2."""
        if start_names is None and end_names is None:
            return set()
        if start_names is None or end_names is None:
            logger.error("The number of --start_name and the --end_name must be the same")
            return set()
        if len(start_names) != len(end_names):
            logger.error("The number of --start_name and the --end_name must be the same")
            return set()

        logger.info("Begin to lookup nodes by start and end nodes...")
        dump_nodes = set()
        for start, end in list(zip(start_names, end_names)):
            nodes_to_end = set()
            que = [end, ]
            while len(que) > 0:
                node_name = que.pop(0)
                if len(node_name) == 0:
                    continue
                if node_name in nodes_to_end:
                    continue
                nodes_to_end.add(node_name)
                if node_name == start:
                    continue
                que += gs.names_to_input_names.get(node_name, [])

            dump_nodes_this_pattern = set()
            que = [start, ]
            while len(que) > 0:
                node_name = que.pop(0)
                if node_name not in nodes_to_end:
                    continue
                if node_name == end:
                    continue
                if node_name in dump_nodes_this_pattern:
                    continue
                dump_nodes_this_pattern.add(node_name)
                que += gs.names_to_output_names.get(node_name, [])

            dump_nodes_this_pattern.add(end)
            dump_nodes.update(dump_nodes_this_pattern)

        return dump_nodes

    @staticmethod
    def _lookup_names_method3(gs, name_prefix):
        """Looks up nodes using method 3."""
        if name_prefix is None:
            return set()
        logger.info("Begin to lookup nodes by name prefixes...")
        dump_nodes = set()
        for name in gs.names_to_node.keys():
            for prefix in name_prefix:
                if name.startswith(prefix):
                    dump_nodes.add(name)
                    break
        return dump_nodes

    @staticmethod
    def extract_sub_graph(input_path, output_path=None,
                         name=None, stop_name=None, stop_type=None, stop_leaves_count=None, layer_number=1,  # extract by node names
                         only_forward=False, only_backward=False,   # extract by node names
                         start_node=None, end_node=None,  # extract by start and end nodes
                         name_prefix=None,  # extract by name prefix
                         without_leaves=False):
        """Extracts a sub-graph from the input graph based on specified criteria."""
        if not output_path:
            output_path = GraphAnalyze._append_file_name_suffix(input_path, "sub")

        logger.info(f"Begin to read in graph from file {input_path}")
        graph_def = GraphAnalyze._load_graph_def_from_pb(input_path)

        gs = GraphAnalyze._build_graph_summary(graph_def)
        if stop_name is None or len(stop_name) == 0:
            stop_name = set()
        else:
            stop_name = set(stop_name)
        if stop_type is None or len(stop_type) == 0:
            stop_type = set()
        else:
            stop_type = set(stop_type)
        dump_node_names = GraphAnalyze._lookup_names_method1(
            gs, name, stop_name, stop_type, stop_leaves_count, layer_number, only_forward, only_backward
        )
        dump_node_names.update(GraphAnalyze._lookup_names_method2(gs, start_node, end_node))
        dump_node_names.update(GraphAnalyze._lookup_names_method3(gs, name_prefix))

        if len(dump_node_names) == 0:
            logger.error("No nodes to dump")
            return -1
        GraphAnalyze._generate_graph(gs, dump_node_names, output_path, without_leaves)
        return 0

    @staticmethod
    def find_by_type(input_path, node_type=None):
        """Finds nodes in the graph by their operation type."""
        logger.info(f"Begin to read in graph from file {input_path}")
        graph_def = GraphAnalyze._load_graph_def_from_pb(input_path)

        node_types_to_names = {}
        if node_type is not None:
            node_type = set(node_type)
            for node in graph_def.node:
                if node.op_type in node_type:
                    if node.op_type in node_types_to_names:
                        node_types_to_names[node.op_type].append(node.name)
                    else:
                        node_types_to_names[node.op_type] = [node.name, ]
        for node_type, node_names in node_types_to_names.items():
            logger.info(f"Node type {node_type}:")
            node_names.sort()
            for node_name in node_names:
                logger.info(f"  {node_name}")

    @staticmethod
    def detect_circle(input_path):
        """Detects circular references in the graph."""
        logger.info(f"Begin to read in graph from file {input_path}")
        graph_def = GraphAnalyze._load_graph_def_from_pb(input_path)
        gs = GraphAnalyze._build_graph_summary(graph_def)
        logger.info("Load graph end")

        # Collect start nodes which have no input or have outer input nodes.
        nodes = []
        seen_nodes = set()
        for name in gs.names_to_node:
            input_names = gs.names_to_input_names[name]
            if len(input_names) == 0:
                nodes.append(name)
                continue
            has_input = False
            all_input_not_in_graph = True
            for input_name in input_names:
                if len(input_name) > 0:
                    has_input = True
                    if input_name not in gs.names_to_node:
                        seen_nodes.add(input_name)
                    else:
                        all_input_not_in_graph = False
            if not has_input or all_input_not_in_graph:
                nodes.append(name)
                continue
        logger.info(f"Start nodes count {len(nodes)}: {nodes}")

        while len(nodes) > 0:
            node = nodes.pop(0)
            if len(node) == 0:
                continue
            seen_nodes.add(node)
            for out_name in set(gs.names_to_output_names.get(node, [])):
                if len(out_name) == 0:
                    continue
                all_input_seen = True
                for out_input_name in set(gs.names_to_input_names.get(out_name, [])):
                    if len(out_input_name) == 0:
                        continue
                    if out_input_name not in seen_nodes:
                        all_input_seen = False
                        break
                if all_input_seen:
                    if out_name in seen_nodes:
                        logger.error(f"Error: node {out_name} in seen node")
                        continue
                    nodes.append(out_name)
        logger.info(f"total num {len(gs.names_to_node)}, seen num {len(seen_nodes)}")

        dump_node_names = set()
        for node_name in gs.names_to_node:
            if node_name in seen_nodes:
                continue
            dump_node_names.add(node_name)
            for in_name in gs.names_to_input_names.get(node_name, []):
                if in_name in seen_nodes:
                    logger.info(f"Maybe circle: {in_name} -> {node_name}")

    @staticmethod
    def find_by_attr(input_path, attrs=None):
        """Finds nodes in the graph by their attributes."""
        logger.info(f"Begin to read in graph from file {input_path}")
        
        if attrs is None or not attrs:
            logger.info("No attribute keys or values provided.")
            return
        
        # 将 attrs 转换为字典
        try:
            keys_to_values = {item.split('=')[0]: item.split('=')[1] for item in attrs}
        except ValueError:
            logger.error("Invalid attribute format. Use key=value.")
            return
        
        graph_def = GraphAnalyze._load_graph_def_from_pb(input_path)
        for node in graph_def.node:
            for attr in node.attribute:
                expect_val = keys_to_values.get(attr.name, None)
                if expect_val is not None:
                    if attr.type == 2:  # Assuming this represents an integer type
                        if str(attr.i) == expect_val:
                            logger.info(f"Node found: {node.name}, OpType: {node.op_type}")
                    else:
                        logger.warning(f"Does not support attr type {attr.type} yet")


    @staticmethod
    def _get_output_node_names(gs):
        """Gets the names of nodes that do not have any outputs."""
        node_names = []
        for node_name, output_names in gs.names_to_output_names.items():
            if len(output_names) == 0:
                node_names.append(node_name)
            if node_name == "Node_Output":
                return ["Node_Output", ]
        return node_names

    @staticmethod
    def _print_diff_nodes(nodes1, nodes2, graph1_name, graph2_name):
        """Prints nodes that are unique to each graph."""
        names_1_only = set(nodes1) - set(nodes2)
        if len(names_1_only) > 0:
            logger.info(f"    Only in graph {graph1_name}:")
            for name in names_1_only:
                logger.info(f"        {name}")
        names_2_only = set(nodes2) - set(nodes1)
        if len(names_2_only) > 0:
            logger.info(f"    Only in graph {graph2_name}:")
            for name in names_2_only:
                logger.info(f"        {name}")

    @staticmethod
    def _print_diff_input_num(node1, node2, gs1, gs2, graph1_name, graph2_name):
        """Prints differences in the number of input nodes between two graphs."""
        name1 = node1.name
        name2 = node2.name
        if name1 == name2:
            node_desc = f"node {name1}"
        else:
            node_desc = f"node {name1} in graph {graph1_name} and {name2} in graph {graph2_name}"
        if len(gs1.names_to_data_input_names[name1]) != len(gs2.names_to_data_input_names[name2]):
            logger.info(f"The data input count are different({len(gs1.names_to_data_input_names[name1])}/{len(gs2.names_to_data_input_names[name2])}) for {node_desc}")
            GraphAnalyze._print_diff_nodes(gs1.names_to_data_input_names[name1], gs2.names_to_data_input_names[name2], graph1_name, graph2_name)
        if len(gs1.names_to_ctrl_input_names[name1]) != len(gs2.names_to_ctrl_input_names[name2]):
            logger.info(f"The control input count are different({len(gs1.names_to_ctrl_input_names[name1])}/{len(gs2.names_to_ctrl_input_names[name2])}) for {node_desc}")
            GraphAnalyze._print_diff_nodes(gs1.names_to_ctrl_input_names[name1], gs2.names_to_ctrl_input_names[name2], graph1_name, graph2_name)

    @staticmethod
    def _get_key_by_type_name(type_no):
        """Maps an attribute type number to its string representation."""
        type_name = onnx.AttributeProto.AttributeType.Name(type_no)
        if type_name.endswith('S'):
            return type_name.lower()
        else:
            return type_name.lower()[0]

    @staticmethod
    def _compare_node(node1, node2, graph1_name, graph2_name, ignore_attr):
        """Compares two nodes for differences."""
        def _print_head_once(node1, node2, graph1, graph2):
            if not getattr(_print_head_once, "printed", False):
                if node1 == node2:
                    logger.info(f"Node name {node1} in graph {graph1} and graph {graph2}")
                    return
                logger.info(f"Node name {node1} in graph {graph1} and node name {node2} in graph {graph2}")
                _print_head_once.printed = True

        if node1.op_type != node2.op_type:
            logger.info(f"The node type are different {node1.op_type}/{node2.op_type} for node {node1.name} in graph {graph1_name} and node {node2.name} in graph {graph2_name}")
            return

        # Compare attributes
        keys_to_attr1 = {attr.name: attr for attr in node1.attribute}
        keys_to_attr2 = {attr.name: attr for attr in node2.attribute}
        keys = list((set(keys_to_attr1.keys()) | set(keys_to_attr2.keys())) - ignore_attr)
        keys.sort()
        for key in keys:
            attr1 = keys_to_attr1.get(key, None)
            attr2 = keys_to_attr2.get(key, None)
            if attr1 is None:
                _print_head_once(node1.name, node2.name, graph1_name, graph2_name)
                logger.warning(f"    The attr {key} does not exist on graph {graph1_name}")
                continue
            if attr2 is None:
                _print_head_once(node1.name, node2.name, graph1_name, graph2_name)
                logger.warning(f"    The attr {key} does not exist on graph {graph2_name}")
                continue
            value1 = getattr(attr1, GraphAnalyze._get_key_by_type_name(attr1.type))
            value2 = getattr(attr2, GraphAnalyze._get_key_by_type_name(attr2.type))
            if value1 != value2:
                _print_head_once(node1.name, node2.name, graph1_name, graph2_name)
                logger.info(f"    The value of attr {key} are different {value1}/{value2}")

    @staticmethod
    def compare(graph1, graph2, ignore_node=None, ignore_attr=None):
        """Compares two ONNX graphs."""
        logger.info(f"Begin to read in graph from file {graph1}")
        if ignore_attr is None:
            ignore_attr = set()
        else:
            ignore_attr = set(ignore_attr)
        if ignore_node is None:
            ignore_node = set()
        else:
            ignore_node = set(ignore_node)
        g1 = GraphAnalyze._load_graph_def_from_pb(graph1)
        gs1 = GraphAnalyze._build_graph_summary(g1)
        logger.info(f"Begin to read in graph from file {graph2}")
        g2 = GraphAnalyze._load_graph_def_from_pb(graph2)
        gs2 = GraphAnalyze._build_graph_summary(g2)

        # Get nodes without output, we think that the name of the output node should be the same
        output_names1 = GraphAnalyze._get_output_node_names(gs1)
        output_names2 = GraphAnalyze._get_output_node_names(gs2)
        output_names1.sort(), output_names2.sort()
        if output_names1 != output_names2:
            logger.info("The output nodes of the two graphs are different.")
            GraphAnalyze._print_diff_nodes(output_names1, output_names2, graph1, graph2)
            return
        if len(output_names1) == 0:
            logger.info("Cannot find output nodes from the graph, do not support this scenario now")
            return
        node_names = list(zip(output_names1, output_names2))
        compared_node = set()

        # Iterate the graph back to front, compare all node's attrs
        while len(node_names) > 0:
            name1, name2 = node_names.pop(0)
            if name1 in compared_node:
                continue
            compared_node.add(name1)
            if name1 in ignore_node or name2 in ignore_node:
                logger.warning(f"Skip comparing node {name1}, {name2}")
                continue
            node1 = gs1.names_to_node.get(name1, None)
            node2 = gs2.names_to_node.get(name2, None)
            if node1 is None or node2 is None:
                continue
            GraphAnalyze._compare_node(node1, node2, graph1, graph2, ignore_attr)
            if len(gs1.names_to_input_names[name1]) != len(gs2.names_to_input_names[name2]):
                GraphAnalyze._print_diff_input_num(node1, node2, gs1, gs2, graph1, graph2)

            # Add nodes for the next iteration
            if len(gs1.names_to_data_input_names[name1]) == len(gs2.names_to_data_input_names[name2]):
                node_names += list(zip(gs1.names_to_data_input_names[name1], gs2.names_to_data_input_names[name2]))
            else:
                # Todo: Find the input node with the same name/type
                pass

            if len(gs1.names_to_ctrl_input_names[name1]) == len(gs2.names_to_ctrl_input_names[name2]):
                node_names += list(zip(gs1.names_to_ctrl_input_names[name1], gs2.names_to_ctrl_input_names[name2]))
            else:
                # Todo: Find the input node with the same name/type
                pass

    @staticmethod
    def strip(input_path, output_path=None):
        """Strips large strings from an ONNX model file."""
        if not output_path:
            output_path = GraphAnalyze._append_file_name_suffix(input_path, "sub")
        logger.info(f"Begin to read from {input_path} and write to {output_path}")
        line_count = drop_count = 0
        c_count = drop_c_count = 0
        with open(output_path, "w") as fw:
            with open(input_path, "r") as fr:
                for line in fr:
                    line_count += 1
                    c_count += len(line)
                    if line.startswith("      s:"):
                        if len(line) > 10240:
                            drop_count += 1
                            drop_c_count += len(line)
                            continue
                    fw.write(line)
        logger.info(f"Dropped lines count {drop_count}, char size {drop_c_count}; total lines count {line_count}, char size {c_count}")

    @staticmethod
    def print_graph_stat(input_path):
        """Prints statistics about the operations in an ONNX graph."""
        graph_def = GraphAnalyze._load_graph_def_from_pb(input_path)

        op_stat = Counter()
        
        def process_node(node):
            op_stat[node.op_type] += 1
            for attr in node.attribute:
                if attr.HasField('g'):  # Check if the attribute has a subgraph
                    for subnode in attr.g.node:
                        process_node(subnode)
        
        for node in graph_def.node:
            process_node(node)

        logger.info("Graph stats:")
        for op, count in sorted(op_stat.items(), key=lambda x: x[0]):
            logger.info(f"\t{op} = {count}")
