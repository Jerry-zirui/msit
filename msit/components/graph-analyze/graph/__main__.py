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

from components.utils.parser import BaseCommand
from components.utils.log import logger, set_log_level, LOG_LEVELS
from graph_extract.graph_extract import GraphAnalyze

LOG_LEVELS_LOWER = [ii.lower() for ii in LOG_LEVELS.keys()]

from components.utils.check.rule import Rule

def check_output_path_legality(value):
    if not value:
        return value
    path_value = value
    try:
        if Rule.input_file().check(path_value, will_raise=True):
            file_stat = FileStat(path_value)
    except Exception as err:
        raise argparse.ArgumentTypeError(f"output path is illegal. Please check.") from err
    if not file_stat.is_basically_legal("write", strict_permission=False):
        raise argparse.ArgumentTypeError(f"output path can not be written. Please check.")
    return path_value


def check_input_path_legality(value):
    if not value:
        return value
    inputs_list = value.split(',')
    for input_path in inputs_list:
        try:
            if Rule.input_file().check(path_value, will_raise=True):
                file_stat = FileStat(input_path)
        except Exception as err:
            raise argparse.ArgumentTypeError(f"input path:{input_path} is illegal. Please check.") from err
        if not file_stat.is_basically_legal('read', strict_permission=False):
            raise argparse.ArgumentTypeError(f"input path:{input_path} is illegal. Please check.")
    return value


class StatCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:

        parser.add_argument(
            "-i",
            "--input",
            type=check_input_path_legality,
            required = True,
            help = "input .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument("-l", "--log-level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")
    
    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.print_graph_stat(args.input_path)

class StripCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:

        parser.add_argument(
            "-i",
            "--input",
            type=check_input_path_legality,
            required = True,
            help = "input .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            '--output',
            '-o',
            required=False,
            type=check_output_path_legality,
            default='./',
            help='output .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt'
        )
        parser.add_argument("-l", "--log-level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.strip(args.input, args.output)



class FindCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        parser.add_argument(
            "-i",
            "--input",
            type=check_input_path_legality,
            required = True,
            help = "input .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "-t",
            "--type",
            nargs='+',
            help = "find by node type"
        )
        parser.add_argument(
            "-a",
            "--attr",
            nargs="+",
            help = "attribute in the form of key=value"
        )
        parser.add_argument("-l", "--log-level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.find_by_type(args.input, args.type)


class FindAttrCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        parser.add_argument(
            "-i",
            "--input",
            type=check_input_path_legality,
            required = True,
            help = "input .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "-a",
            "--attr",
            nargs="+",
            help = "attribute in the form of key=value"
        )
        parser.add_argument("-l", "--log-level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.find_by_attr(args.input, args.attr)


class DetectCircleCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        
        parser.add_argument(
            "-i",
            "--input",
            type=check_input_path_legality,
            required = True,
            help = "input .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument("-l", "--log-level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.detect_circle(args.input)

class CompareCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        
        parser.add_argument(
            "--graph1",
            type=check_input_path_legality,
            required = True,
            help = "The first graph pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "--graph2",
            type=check_input_path_legality,
            required = True,
            help = "The second graph pbtxt path.E.g:--input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "--ignore-node",
            nargs="+",
            help = "Skip to compare nodes by name in the first graph"
        )    
        parser.add_argument(
            "--ignore-attr",
            nargs="+",
            help = "Skip to compare attributes by name in the first graph"
        )
        parser.add_argument("-l", "--log-level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.compare(args.gragh1, args.graph2, args.ignore_node, args.ignore_attr)

        
class ExtractCommand(BaseCommand):
    def add_arguments(self, parser, **kwargs) -> None:
        parser.add_argument(
            "-i"
            "--input",
            type=check_input_path_legality,
            required=True,
            help="input .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "-o"
            "--output",
            type=check_output_path_legality,
            help="output .pbtxt file. E.g., --input /xx/xxxx/xx.pbtxt"
        )
        parser.add_argument(
            "--start-node",
            nargs="+",
            help="dest nodes. E.g: --start-node node1 --start-node node2"
        )
        parser.add_argument(
            "--end-node",
            nargs="+",
            help="source nodes. E.g: --end-node node1 --end-node node2"
        )
        parser.add_argument(
            "--name",
            nargs="+",
            help="Specifies the node name of the dump. This option can be used repeatedly to specify multiple nodes. E.g: --name node1 --name node2"
        )
        parser.add_argument(
            "--layer-number",
            type=int,
            default=1,
            help="front and back layers. E.g: --layer-number 2"
        )
        parser.add_argument(
            "--only-forward",
            action='store_true',
            help="only dump nodes forward. E.g: --only-forward"
        )
        parser.add_argument(
            "--only-backward",
            action='store_true',
            help="only dump nodes backward. E.g: --only-backward"
        )
        parser.add_argument(
            "--name-prefix",
            nargs="+",
            help="Specifies the prefix name of node of the dump. This option can be used repeatedly to specify multiple nodes.. E.g: --name-prefix prefix1 --name-prefix prefix2"
        )
        parser.add_argument(
            "--without-leaves",
            action='store_true',
            help="Without leaves when generate the result graph. E.g: --without-leaves"
        )
        parser.add_argument(
            "--stop-leaves-count",
            type=int,
            default=0,
            help="Specify a node type which stop the extract iteration. E.g: --stop-leaves-count 10"
        )
        parser.add_argument(
            "--stop-name",
            nargs="+",
            help="Specify a node name which stop the extract iteration. E.g: --stop-name stop1 --stop-name stop2"
        )
        parser.add_argument(
            "--stop-type",
            nargs="+",
            help="Specify a node type which stop the extract iteration. E.g: --stop-type type1 --stop-type type2"
        )
        parser.add_argument("-l", "--log-level", default="info", choices=LOG_LEVELS_LOWER, help="specify log level")

    def handle(self, args, **kwargs) -> None:
        set_log_level(args.log_level)
        GraphAnalyze.extract_sub_graph(args.input, args.output, args.name, args.start_node, args.end_node, 
                                        args.layer_number, args.only_forward, args.only_backward, args.name_prefix, 
                                        args.without_leaves, args.stop_leaves_count, args.stop_name, args.stop_type)

        


def get_cmd_instance():
    graph-analyze_help_info = "Graph analyze Tools."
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
    return BaseCommand("graph-analyze", graph-analyze_help_info, instances)
