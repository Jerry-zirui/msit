# -*- coding: utf-8 -*-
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
from argparse import ArgumentParser

from components.graph_analyze.msit_graph.inspect.scan import DynamicShape
from components.graph_analyze.msit_graph.inspect.io import save_dym_op, load_pb_graph


def execute(args):
    if args.type == "dshape":
        pb_graph = load_pb_graph(args.graph_path)
        dym_ops = DynamicShape(pb_graph).find_dynamic_shape_op()
        if os.path.isdir(args.output):
            save_dym_op(dym_ops, os.path.join(args.output, "dynamic_shape_ops.txt"))
        else:
            raise Exception("Please check if the directory exists.")


def add_arguments_for_inspect(graph_subparsers):
    inspect_parser = graph_subparsers.add_parser(
        "inspect", help="Scan the pbtxt graph to obtain dynamic shape operators."
    )
    inspect_parser.add_argument(
        "-gp", "--graph-path", dest="graph_path", type=str, required=True, help="<str> The path of .pbtxt."
    )
    inspect_parser.add_argument(
        "-t", "--type", dest="type", type=str, required=True, choices=["dshape"], \
        help="<str> The scan currently supports only dynamic shape inspection."
    )
    inspect_parser.add_argument(
        "-o", "--output", dest="output", type=str, default="./", 
        help="<str> A directory path, generate a table of dynamic shape operators with headers: Op_name, "
        "Input_name, and Output_name."
    )


def main():
    parser = ArgumentParser(prog="msit")

    subparsers = parser.add_subparsers()
    graph_parser = subparsers.add_parser("graph", help="Graph analyze tools.")
    graph_subparsers = graph_parser.add_subparsers()
    add_arguments_for_inspect(graph_subparsers)

    parser.set_defaults(run=execute)

    args = parser.parse_args()
    if hasattr(args, "run"):
        args.run(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
