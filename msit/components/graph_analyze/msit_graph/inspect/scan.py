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


class DynamicShape:
    def __init__(self, graph):
        self.graph = graph

    @staticmethod
    def is_dynamic_shape(node):
        def is_dynamic_shape_attr(attr):
            return (attr.name == "_is_unknown_shape" or attr.name == "_force_unknown_shape") and attr.i == 1
        for attr in node.attribute:
            if is_dynamic_shape_attr(attr):
                return True
        return False

    def build_node_index(self):
        node_index = {}
        for node in self.graph.node:
            for output in node.output:
                node_index[output] = node
        return node_index

    def find_dynamic_shape_op(self):
        dynamic_to_static_edges = []
        node_index = self.build_node_index()
        for node in self.graph.node:
            if not node.output:
                continue
            for input_name in node.input:
                if input_name in node_index:
                    prev_node = node_index[input_name]
                    if not prev_node.output:
                        continue  
                    if self.is_dynamic_shape(node):
                        dynamic_op = (node.name, input_name, node.output[0])
                        if dynamic_op not in dynamic_to_static_edges:
                            dynamic_to_static_edges.append(dynamic_op)
        return dynamic_to_static_edges
