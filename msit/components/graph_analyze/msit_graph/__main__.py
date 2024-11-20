# Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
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

import argparse

from components.utils.parser import BaseCommand
from components.utils.file_open_check import FileStat
from components.utils.log import logger, set_log_level, LOG_LEVELS
from msit_graph.graph_extract.graph_extract import GraphAnalyze

LOG_LEVELS_LOWER = [ii.lower() for ii in LOG_LEVELS.keys()]

def check_output_path_legality(value):
    if not value:
        return value
    path_value = value
    try:
        file_stat = FileStat(path_value)
    except FileNotFoundError:
        raise argparse.ArgumentTypeError(f"output path '{path_value}' does not exist.")
    except PermissionError:
        raise argparse.ArgumentTypeError(f"permission denied for output path '{path_value}'.")
    except Exception as err:
        raise argparse.ArgumentTypeError(f"an unexpected error occurred while checking the output path '{path_value}': {err}")
    if not file_stat.is_basically_legal("write", strict_permission=False):
        raise argparse.ArgumentTypeError(f"output path '{path_value}' cannot be written to.")
    return path_value

def check_input_path_legality(value):
    if not value:
        return value
    inputs_list = value.split(',')
    for input_path in inputs_list:
        try:
            file_stat = FileStat(input_path)
        except FileNotFoundError:
            raise argparse.ArgumentTypeError(f"input path '{input_path}' does not exist.")
        except PermissionError:
            raise argparse.ArgumentTypeError(f"permission denied for input path '{input_path}'.")
        except Exception as err:
            raise argparse.ArgumentTypeError(f"an unexpected error occurred while checking the input path '{input_path}': {err}")
        if not file_stat.is_basically_legal('read', strict_permission=False):
            raise argparse.ArgumentTypeError(f"input path '{input_path}' cannot be read.")
    return value


class StatCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:

        parser.add_argument(
            "-i",
            "--input",
            dest = "input",
            type=check_input_path_legality,
            required = True,
            help = "input pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument("-l", "--log-level", dest="log_level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")
    
    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.print_graph_stat(args.input)

class StripCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:

        parser.add_argument(
            "-i",
            "--input",
            dest = "input",
            type=check_input_path_legality,
            required = True,
            help = "input pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            '--output',
            '-o',
            dest="output",
            required=False,
            type=check_output_path_legality,
            default='./',
            help='output pbtxt path.E.g:--output /xx/xxxx/xx.pbtxt'
        )
        parser.add_argument("-l", "--log-level", dest="log_level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.strip(args.input, args.output)



class FindCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        parser.add_argument(
            "-i",
            "--input",
            dest = "input",
            type=check_input_path_legality,
            required = True,
            help = "input pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "-t",
            "--type",
            dest = "type",
            nargs='+',
            help = "find by node type"
        )
        parser.add_argument(
            "-a",
            "--attr",
            dest = "attr",
            default = None,
            action="append",
            help = "attribute in the form of key=value"
        )
        parser.add_argument("-l", "--log-level", dest="log_level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.find_by_type(args.input, args.type)


class FindAttrCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        parser.add_argument(
            "-i",
            "--input",
            dest = "input",
            type=check_input_path_legality,
            required = True,
            help = "input pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "-a",
            "--attr",
            dest = "attr",
            default = None,
            action="append",
            help = "attribute in the form of key=value"
        )
        parser.add_argument("-l", "--log-level", dest="log_level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.find_by_attr(args.input, args.attr)


class DetectCircleCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        
        parser.add_argument(
            "-i",
            "--input",
            dest = "input",
            type=check_input_path_legality,
            required = True,
            help = "input pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument("-l", "--log-level", dest="log_level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.detect_circle(args.input)

class CompareCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        
        parser.add_argument(
            "--graph1",
            dest = "graph1",
            type=check_input_path_legality,
            required = True,
            help = "The first graph pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "--graph2",
            dest = "graph2",
            type=check_input_path_legality,
            required = True,
            help = "The second graph pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "--ignore_node",
            dest = "ignore_node",
            default = None,
            action="append",
            help = "Skip to compare nodes by name in the first graph"
        )    
        parser.add_argument(
            "--ignore_attr",
            dest = "ignore_attr",
            default = None,
            action="append",
            help = "Skip to compare attributes by name in the first graph"
        )
        parser.add_argument("-l", "--log-level", dest="log_level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.compare(args.graph1, args.graph2, args.ignore_node, args.ignore_attr)

        
class ExtractCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        parser.add_argument(
            "--input",
            dest="input",
            type=check_input_path_legality,
            required=True,
            help="input pb path. E.g: --input /path/to/input.pb"
        )
        parser.add_argument(
            "--output",
            dest="output",
            type=str,
            help="output pb path. E.g: --output /path/to/output.pb"
        )
        parser.add_argument(
            "--start_node",
            dest="start_node",
            default=None,
            action="append",
            help="dest nodes. E.g: --start_node node1 --start_node node2"
        )
        parser.add_argument(
            "--end_node",
            dest="end_node",
            default=None,
            action="append",
            help="source nodes. E.g: --end_node node1 --end_node node2"
        )
        parser.add_argument(
            "--name",
            dest="name",
            default=None,
            action="append",
            help="Specifies the node name of the dump. This option can be used repeatedly to specify multiple nodes. E.g: --name node1 --name node2"
        )
        parser.add_argument(
            "--layer_number",
            dest="layer_number",
            type=int,
            default=1,
            help="front and back layers. E.g: --layer_number 2"
        )
        parser.add_argument(
            "--only_forward",
            dest="only_forward",
            action='store_true',
            help="only dump nodes forward. E.g: --only_forward"
        )
        parser.add_argument(
            "--only_backward",
            dest="only_backward",
            action='store_true',
            help="only dump nodes backward. E.g: --only_backward"
        )
        parser.add_argument(
            "--name_prefix",
            dest="name_prefix",
            default=None,
            action="append",
            help="Specifies the prefix name of node of the dump. This option can be used repeatedly to specify multiple nodes.. E.g: --name_prefix prefix1 --name_prefix prefix2"
        )
        parser.add_argument(
            "--without_leaves",
            dest="without_leaves",
            action='store_true',
            help="Without leaves when generate the result graph. E.g: --without_leaves"
        )
        parser.add_argument(
            "--stop_leaves_count",
            dest="stop_leaves_count",
            type=int,
            default=20,
            help="Specify a node type which stop the extract iteration. E.g: --stop_leaves_count 10"
        )
        parser.add_argument(
            "--stop_name",
            dest="stop_name",
            default=None,
            action="append",
            help="Specify a node name which stop the extract iteration. E.g: --stop_name stop1 --stop_name stop2"
        )
        parser.add_argument(
            "--stop_type",
            dest="stop_type",
            default=None,
            action="append",
            help="Specify a node type which stop the extract iteration. E.g: --stop_type type1 --stop_type type2"
        )
        parser.add_argument("-l", "--log-level", dest="log_level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.extract_sub_graph(args.input, args.output,
                         args.name, args.stop_name, args.stop_type, args.stop_leaves_count, args.layer_number=1,  # extract by node names
                         args.only_forward, args.only_backward,   # extract by node names
                         args.start_node, args.end_node,  # extract by start and end nodes
                         args.name_prefix,  # extract by name prefix
                         args.without_leaves)

        


def get_cmd_instance():
    graph_analyze_help_info = "Graph analyze Tools."
    stat_cmd_instance = StatCommand("stat", "Print stat")
    strip_cmd_instance = StripCommand("strip", "Strip the weight data which have a huge size. This could be useful if the pbtxt has a huge size that can not even be loaded by this tool")
    find_cmd_instance = FindCommand("find", "Find by node type")
    find_attr_cmd_instance = FindAttrCommand("find_attr", "Find by node attr")
    detect_circle_cmd_instance = DetectCircleCommand("detect_circle", "Detects circle dependencies on graphs")
    compare_cmd_instance = CompareCommand("compare", "Compare two graphs.")
    extract_cmd_instance= ExtractCommand("extract", """Extract submaps. There are two extraction modes: center diffusion and start-end.
    The center diffusion mode is as follows: Specify one or more nodes as the diffusion center, and then dump the multi-layer nodes upward or downward.
    The start-end mode is to specify one or more groups of start nodes and end nodes, and dump all nodes between the start and end nodes.""")

    instances = [
        stat_cmd_instance, strip_cmd_instance, find_cmd_instance, detect_circle_cmd_instance, compare_cmd_instance, 
        extract_cmd_instance
    ]
    return BaseCommand("graph_analyze", graph_analyze_help_info, instances)
