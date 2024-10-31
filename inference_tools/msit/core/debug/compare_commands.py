# Copyright (c) 2023-2023 Huawei Technologies Co., Ltd.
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

from argparse import RawTextHelpFormatter

from msit.common.log import MsitLogger
from msit.common.const import Const
from msit.common.utils import MsitCommand, get_current_time


class CompareCommand(MsitCommand):
    @staticmethod
    def add_arguments(subparsers):
        parser = subparsers.add_parser("compare", help=Const.SUBCOMMANDS.get("compare"), \
                                       formatter_class=RawTextHelpFormatter)

        req = parser.add_argument_group('Required arguments')
        req.add_argument("-mp", "--my-path", dest="my_path", type=str, required=True, \
                         help="<str> Compared data path, supporting a single file path or a folder. Default: None")
        req.add_argument("-gp", "--golden-path", dest="golden_path", type=str, required=True, \
                         help="<str> Benchmark data path, supporting a single file path or a folder. Default: None")

        opt = parser.add_argument_group('Optional arguments')
        opt.add_argument("-o", "--output", dest="output", type=str, \
                         help="<str> Output path for comparison results. Default: ./msit_compare_{TIMESTAMP}/")
        opt.add_argument("-iow", "--is-output-with-weight", dest="output_with_weight", action="store_true", \
                         default=False, \
                         help="""<bool> Whether output a CSV file, 
        comparing quantized and float weights of the large model. Default: False""")
        opt.add_argument("-oms", "--output-model-size", dest="output_model_size", type=list, nargs="+", default=[], \
                         help="<list> Set the output size of the model. Default: []")
        opt.add_argument("-omn", "--output-model-nodes", dest="output_model_nodes", type=list, nargs="+", default=[], \
                         help="<list> Set the model output nodes. Default: []")
        opt.add_argument("-ioa", "--is-output-advice", dest="is_output_advice", action="store_true", default=False, \
                         help="<bool> Whether to perform data analysis and provide advice. Default: False")
        opt.add_argument("-ioco", "--is-only-cmp-output", dest="is_cmp_output", action="store_true", \
                         default=False, \
                         help="<bool> Whether it compares only the final output. Default: False")
        opt.add_argument("-ib2n", "--is-bin2npy", dest="is_bin2npy", action="store_true", default=False, \
                         help="<bool> Whether to convert the .bin file to .npy format. Default: False")
        opt.add_argument("-icso", "--is-cmp-single-op", dest="is_cmp_single_op", action="store_true", default=False, \
                         help="<bool> Whether only single operators are being compared. Default: False")
        opt.add_argument("-mcs", "--max-cmp-size", dest="max_cmp_size", type=int, \
                         help="<int> Maximum number of bytes to compare. Default: None")
        opt.add_argument("-q", "--quant-fusion-rule-json", dest="quant_fusion_rule_json", type=str, \
                         help="<str> Mapping JSON file for quant fusion rule. Default: None")
        opt.add_argument("-opj", "--ops-json", dest="ops_json", type=str, \
                         help="<str> JSON file for operators matching rules between CPU and NPU.")

        opt.add_argument("-mf", "--op-mapping-file", dest="op_mapping_file", type=str, \
                         help="<str> File to display the operator type mapping for ATB and PyTorch. Default: None")
        opt.add_argument("-cmpl", "--cmp-level", dest="cmp_level", type=str, default="layer", \
                         choices=["layer","token"], help="<str> Compare level. Default: layer")
        opt.add_argument("-cusa", "--custom-algorithms", dest="custom_algorithms", type=list, nargs="+", default=[], \
                         help="""<list> Specify a custom comparison algorithm in the format: python_file.py:function
        e.g., -cusa python_file.py:foo python_file.py:foo2. Default: []""")
        opt.add_argument("-di", "--device-id", dest="device_id", type=int, \
                         help="<int> Device ID for compare data. Default: None")

        opt.add_argument("-logl", "--log-level", dest="log_level", type=str, default="info", \
                         choices=["debug", "info", "warning", "error"], \
                         help="<str> Set the logging level (e.g., debug, info, warning, error). Default: info")
        parser.set_defaults(func=CompareCommand.execute)

    @staticmethod
    def execute(args):
        args.current_time = get_current_time(used_for_log=False)
        args.logger = MsitLogger(args.log_level)
        print("Executing compare with parameters:", args)
