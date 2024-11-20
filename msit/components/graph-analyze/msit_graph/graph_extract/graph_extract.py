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

import os
import sys
import copy
import argparse
import onnx

from collections import Counter
from collections import defaultdict

from google.protobuf import text_format

from components.utils.log import logger
from components.utils.file_open_check import ms_open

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
    def __init__(self):
        pass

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
        try:
            with ms_open(path, "rb") as f:
                data = f.read()
                model = onnx.ModelProto()
                text_format.Parse(data, model)
        except OpenException as oe:
            logger.error(f"OpenException occurred: {oe}")
        except FileNotFoundError as fnf:
            logger.error(f"File not found: {fnf}")
        except PermissionError as pe:
            logger.error(f"Permission error: {pe}")
        except text_format.ParseError as pe:
            logger.error(f"Parse error: {pe}")
        except Exception as e:
            logger.error(f"An unexpected error occurred: {e}")
        else:
            logger.info(f"Load {path} success!")
            return model.graph

    @staticmethod
    def _save_graph_def(graph_def, path, as_text=False):
        """Saves an ONNX graph definition to a file, optionally in text format."""
        model_def = onnx.helper.make_model(graph_def, producer_name='onnx-subgraph')
        if as_text:
            try:
                with ms_open(path, "w") as f:
                f.write(text_format.MessageToString(model_def))
            except OpenException as oe:
                logger.error(f"OpenException occurred: {oe}")
            except FileNotFoundError as fnf:
                logger.error(f"File not found: {fnf}")
            except PermissionError as pe:
                logger.error(f"Permission error: {pe}")
            except text_format.ParseError as pe:
                logger.error(f"Parse error: {pe}")
            except Exception as e:
                logger.error(f"An unexpected error occurred: {e}")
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
        if not tensor_name:
            return 0, ""
        name_and_index = tensor_name.rsplit(":", 1)
        if len(name_and_index) != 2:
            logger.warning(f"Invalid node input {tensor_name}")
        name, index = tensor_name.rsplit(":", 1)
        return int(index), name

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
            if not node.output and gs.names_to_output_names.get(node_name):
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
    while dump_tasks:
        node_name, direction, depth = dump_tasks.pop(0)
        
        if not node_name or node_name in stop_names:
            continue
        
        node = gs.names_to_node.get(node_name)
        if not node or node.op_type in stop_types:
            continue

        if depth >= layer_num:
            continue

        dump_node_names.add(node_name)

        if direction == 'forward':
            output_node_names = gs.names_to_output_names.get(node_name, [])
            if stop_leaves_count == 0 or len(output_node_names) < stop_leaves_count:
                """If stop_leaves_count is the default value or 
                the in/out degree of a backbone node is less than stop_leaves_count, continue extracting."""
                dump_tasks.extend((output_node_name, direction, depth + 1) for output_node_name in output_node_names)
        else:
            input_node_names = gs.names_to_input_names.get(node_name, [])
            if stop_leaves_count == 0 or len(input_node_names) < stop_leaves_count:
                dump_tasks.extend((input_node_name, direction, depth + 1) for input_node_name in input_node_names)

    return dump_node_names

    @staticmethod
    def _generate_graph(gs, backbone_names, output_path, without_leaves):
        """Generates a sub-graph based on specified backbone nodes."""
        dump_names = set()
        for backbone in backbone_names:
            if not backbone:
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
            if dump_node:
                dump_nodes.append(dump_node)
        dump_nodes.sort(key=lambda node: gs.names_to_seq_num[node.name])

        out = onnx.GraphProto()
        for dump_node in dump_nodes:
            out.node.extend([copy.deepcopy(dump_node)])

        logger.info(f"Save to {output_path}")
        logger.info(f"Total nodes = {len(out.node)}")
        GraphAnalyze._save_graph_def(out, output_path, as_text=True)

    @staticmethod
    def _find_nodes_by_start_names(gs, name=None, stop_names=None, stop_types=None, stop_leaves_count=0,
                              layer_number=1, only_forward=False, only_backward=False):
        """Finds nodes starting from specified names."""
        if not name:
            return set()
        lookup_directions = GraphAnalyze.LOOKUP_ALL
        if only_forward:
            lookup_directions ^= GraphAnalyze.LOOKUP_BACKWARD
        if only_backward:
            lookup_directions ^= GraphAnalyze.LOOKUP_FORWARD
        if not lookup_directions:
            logger.error("The --only_forward and --only_backward cannot exist at the same time")
            return set()

        start_nodes = [node_name for node_name in name if node_name in gs.names_to_node]

        logger.info(f"Begin to find dump nodes, start nodes {start_nodes}")
        return GraphAnalyze._lookup_dump_nodes(
            gs, start_nodes, stop_names, stop_types, stop_leaves_count, layer_number, lookup_directions
        )

    @staticmethod
    def _find_nodes_between_start_and_end(gs, start_names=None, end_names=None):
        """Finds nodes between specified start and end names."""
        if start_names is None or end_names is None:
            logger.error("Both --start_name and --end_name must be provided")
            return set()

        if len(start_names) != len(end_names):
            logger.error("The number of --start_name and the --end_name must be the same")
            return set()

        logger.info("Begin to lookup nodes by start and end nodes...")
        dump_nodes = set()
        for start, end in zip(start_names, end_names):
            nodes_to_end = set()
            que = [end, ]
            while que:
                node_name = que.pop(0)
                if not node_name or node_name in nodes_to_end or node_name == start:
                    continue
                nodes_to_end.add(node_name)
                que.extend(gs.names_to_input_names.get(node_name, []))

            dump_nodes_this_pattern = set()
            que = [start, ]
            while que:
                node_name = que.pop(0)
                if node_name in dump_nodes_this_pattern or node_name == end or node_name not in nodes_to_end:
                    continue
                dump_nodes_this_pattern.add(node_name)
                que.extend(gs.names_to_output_names.get(node_name, []))

            dump_nodes_this_pattern.add(end)
            dump_nodes.update(dump_nodes_this_pattern)

        return dump_nodes

    @staticmethod
    def _find_nodes_by_prefixes(gs, name_prefix):
        """Finds nodes matching specified prefixes."""
        if name_prefix is None:
            return set()
        logger.info("Begin to lookup nodes by name prefixes...")
        dump_nodes = set()
        for name in gs.names_to_node.keys():
            if any(name.startswith(prefix) for prefix in name_prefix):
                dump_nodes.add(name)
                    break
        return dump_nodes

    @staticmethod
    def extract_sub_graph(input_path, output_path=None,
                         name=None, stop_name=None, stop_type=None, stop_leaves_count=0, layer_number=1,  # extract by node names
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
        if not stop_name:
            stop_name = set()
        else:
            stop_name = set(stop_name)
        if not stop_type:
            stop_type = set()
        else:
            stop_type = set(stop_type)
        dump_node_names = GraphAnalyze._find_nodes_by_start_names(
            gs, name, stop_name, stop_type, stop_leaves_count, layer_number, only_forward, only_backward
        )
        dump_node_names.update(GraphAnalyze._find_nodes_between_start_and_end(gs, start_node, end_node))
        dump_node_names.update(GraphAnalyze._find_nodes_by_prefixes(gs, name_prefix))

        if not dump_node_names:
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
                if node.op_type in node_types:
                    node_types_to_names.setdefault(node.op_type, []).append(node.name)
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
            input_names = gs.names_to_input_names.get(name, [])
            if not input_names:
                nodes.append(name)
                continue
            
            has_valid_input = False
            for input_name in input_names:
                if len(input_name) > 0 and input_name in gs.names_to_node:
                    has_valid_input = True
                    break
            
            if not has_valid_input:
                nodes.append(name)

        logger.debug(f"Start nodes count {len(nodes)}: {nodes}")

        while len(nodes) > 0:
            node = nodes.pop(0)
            if not node:
                continue
            seen_nodes.add(node)
            for out_name in set(gs.names_to_output_names.get(node, [])):
                if not out_name:
                    continue
                all_input_seen = True
                for out_input_name in set(gs.names_to_input_names.get(out_name, [])):
                    if not out_input_name:
                        continue
                    if out_input_name not in seen_nodes:
                        all_input_seen = False
                        break
                if all_input_seen:
                    if out_name in seen_nodes:
                        logger.debug(f"Node {out_name} in seen node")
                        continue
                    nodes.append(out_name)
        logger.debug(f"total num {len(gs.names_to_node)}, seen num {len(seen_nodes)}")

        dump_node_names = set()
        is_circle = False
        for node_name in gs.names_to_node:
            if node_name in seen_nodes:
                continue
            dump_node_names.add(node_name)
            for in_name in gs.names_to_input_names.get(node_name, []):
                if in_name in seen_nodes:
                    is_circle = True
                    logger.info(f"Maybe circle: {in_name} -> {node_name}")
        if not is_circle:
            logger.info(f"There is no circle")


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
    def strip(input_path, output_path=None):
        """Strips large strings from an ONNX model file."""
        if not output_path:
            output_path = GraphAnalyze._append_file_name_suffix(input_path, "sub")
        logger.info(f"Begin to read from {input_path} and write to {output_path}")
        line_count = drop_count = 0
        c_count = drop_c_count = 0
        try:
            with ms_open(input_path, "r") as fr, ms_open(output_path, "w") as fw:
                for line in fr:
                    line_count += 1
                    c_count += len(line)
                    
                    if line.startswith("      s:") and len(line) > 10240:
                        drop_count += 1
                        drop_c_count += len(line)
                        logger.info(f"Dropped line {line_count}: {line[:50]}...")
                        continue
                    
                    fw.write(line)
        except OpenException as oe:
            logger.error(f"OpenException occurred: {oe}")
        except FileNotFoundError as fnf:
            logger.error(f"File not found: {fnf}")
        except PermissionError as pe:
            logger.error(f"Permission error: {pe}")
        except text_format.ParseError as pe:
            logger.error(f"Parse error: {pe}")
        except Exception as e:
            logger.error(f"An unexpected error occurred: {e}")
        finally:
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
