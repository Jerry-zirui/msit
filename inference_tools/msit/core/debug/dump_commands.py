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


class DumpCommand(MsitCommand):
    @staticmethod
    def add_arguments(subparsers):
        parser = subparsers.add_parser("dump", help=Const.SUBCOMMANDS.get("dump"), formatter_class=RawTextHelpFormatter)

        req = parser.add_argument_group("Required arguments")
        req.add_argument("-eom", "--exec-or-model", dest="exec_or_model", type=str, required=True, \
                         help="""<str> If `--exec-or-model` ends with .sh or .py, execute an online dump. Default: None
        If it ends with .pb/.saved_model (TensorFlow), .onnx (ONNX), or .prototxt (Caffe), execute an offline dump.""")
        req.add_argument("-f", "--framework", dest="framework", type=str, \
                         choices=["atb", "torch_air", "mindie_torch", "pytorch"], \
                         help="""<str> Framework for online dump. Default: None
        If `--exec-or-model` ends with .sh or .py, `--framework` is required.""")

        opt = parser.add_argument_group("Optional arguments")
        opt.add_argument("-dp", "--dump-path", dest="dump_path", type=str, \
                         help="<str> Directory for data dump. Default: ./msit_dump_{TIMESTAMP}/")
        opt.add_argument("-is", "--is-statistical", dest="is_statistical", action="store_true", default=False, \
                         help="""<bool> Whether only computes the tensor's statistics, including:
        type, shape, max, min, mean, and norm. Default: False """)
        opt.add_argument("-di", "--device-id", dest="device_id", type=int, \
                         help="<int> Device ID for dumping data. Default: None")
        opt.add_argument("-tp", "--tensor-part", dest="tensor_part", type=int, default=2, choices=[0, 1, 2], \
                         help="""<int> The portion to dump tensors. Default: 2
        0: dump input tensors
        1: dump output tensor
        2: dump input tensor and output tensor""")
        opt.add_argument("-t", "--type", dest="type", type=list, nargs="+", \
                         help="""<list> Dump types, include:
        model, module, layer, op, kernel, tensor, cpu_profiling, and onnx. Default: None
        Note that different frameworks support different types:
            - ATB: model, layer, op, kernel, tensor, cpu_profiling, onnx;
            - PyTorch: module, op.
            """)
        opt.add_argument("-ml", "--module-list", dest="module_list", type=list, nargs="+", default=[], \
                         help="<list> The module to hook. Default: []")
        opt.add_argument("-ll", "--layer-list", dest="layer_list", type=list, nargs="+", default=[], \
                         help="<list> The name of the layer to dump. Default: []")
        opt.add_argument("-ol", "--operator-list", dest="operator_list", type=list, nargs="+", default=[], \
                         help="<list> The name of the operator to dump. Default: []")
        opt.add_argument("-kl", "--kernel-list", dest="kernel_list", type=list, nargs="+", default=[], \
                         help="<list> The name of the kernel to dump. Default: []")
        opt.add_argument("-tensorl", "--tensor-list", dest="tensor_list", type=list, nargs="+", default=[], \
                         help="<list> The name of the tensor to dump. Default: []")
        opt.add_argument("-tokenl", "--token-list", dest="token_list", type=list, nargs="+", default=[], \
                         help="""<list> The index of the token to dump. Default: []
                         """)

        opt.add_argument("-logl", "--log-level", dest="log_level", type=str, default="info", \
                         choices=["debug", "info", "warning", "error"], \
                         help="<str> Set the logging level (e.g., debug, info, warning, error). Default: info")
        opt.add_argument("-s", "--seed", dest="seed", type=int, help="<int> Random seed. Default: None")

        atb_args = parser.add_argument_group("Supports only Ascend Transformer Boost (ATB) arguments")
        atb_args.add_argument("-idd", "--is-dump-desc", dest="is_dump_desc", action="store_true", default=False, \
                              help="<bool> Whether dump description information for tensor. Default: False")
        atb_args.add_argument("-opids", "--operator-ids", dest="operator_ids", type=list, nargs="+", default=[], \
                              help="""<list> Dump tensor with a specific ID. Default: []
        e.g., -opids 2 3_1 5_2_1 """)
        atb_args.add_argument("-idco", "--is-dump-child-operator", dest="is_dump_child_operator", \
                              action="store_true", \
                              default=False, help="<bool> Whether dump child operators for tensor. Default: False")
        atb_args.add_argument("-dt", "--dump-time", dest="dump_time", type=int, default=3, choices=[0, 1, 2, 3], \
                              help="""<int> Timing of tensor dumping. Default: 3
        0: dump tensors before execution
        1: dump tensors after execution
        2: dump tensors before and after execution
        3: dump input tensors before execution and output tensors after execution""")
        atb_args.add_argument("-idt", "--is-dump-tiling", dest="is_dump_tiling", action="store_true", \
                              default=False, help="<bool> Whether dump tiling data for tensor. Default: False")

        torchair_args = parser.add_argument_group("Supports only Torch-air arguments")
        torchair_args.add_argument("-fsj", "--fusion-switch-json", dest="fusion_switch_json", type=str, \
                                   help="<str> A JSON file Whether dump fusion data in GE mode. Default: None")

        torch_args = parser.add_argument_group("Supports only PyTorch arguments")
        torch_args.add_argument("-idll", "--is-dump-last-logits", dest="is_dump_last_logits", action="store_true", \
                                default=False, help="<bool> Whether dump last logits. Default: False")
        torch_args.add_argument("-idw", "--is-dump-weight", dest="is_dump_weight", action="store_true", \
                                default=False, help="<bool> Whether dump weight. Default: False")

        offline_args = parser.add_argument_group("Supports only offline model arguments")
        offline_args.add_argument("-i", "--input", dest="input", type=list, nargs="+", default=[], \
                                  help="""<list> Model input path supports format conversion, npy -> bin. Default: []
        e.g., -i ./input_0.npy ./input_1.bin """)
        offline_args.add_argument("-ins", "--input-shape", dest="input_shape", type=list, nargs="+", default=[], \
                                  help="""<list> The shape of the model input file. Default: []
        e.g., -ins input_0:1,224,224,3 input_2:5,224,224,6 """)
        opt.add_argument("-dsr", "--dym-shape-range", dest="dym_shape_range", type=list, nargs="+", default=[], \
                         help="""<list> Threshold range for dynamic shapes. Default: None
        if set, shapes will be dumped sequentially based on the list of shapes provided in the parameter. 
        (only supports ONNX models). """)

        offline_args.add_argument("-w", "--weight", dest="weight", type=str, \
                                  help="""<str> When using `--exec-or-model xxx.prototxt`, the weight file is required.
        Default: None""")
        offline_args.add_argument("-iofs", "--is_offonnx-fusion-switch", dest="is_offonnx_fusion_switch", \
                                  action="store_false", default=True, \
                                    help="<bool> ONNX Runtime operator fusion switch. Default: True")
        offline_args.add_argument("-sms", "--saved-model-signature", dest="saved_model_signature", type=str, \
                                  default="serving_default", \
                                    help="""<str> Required signature for loading a saved_model in TensorFlow v2.6.
        Default: serving_default""")
        offline_args.add_argument("-smts", "--saved-model-tag-set", dest="saved_model_tag_set", type=list, nargs="+", \
                                  default=["serve"], \
                                    help="""<list> Tags for loading a saved_model as a session in TensorFlow v2.6, 
        allowing loading of different model parts based on tags. Default: serve""")
        offline_args.add_argument("-d", "--device", dest="device", type=str, default="cpu", choices=["cpu", "npu"], \
                                  help="""<str> Device type, supporting CPU and NPU; currently, 
        only saved_model format is supported on NPU. Default: cpu""")
        offline_args.add_argument("-tfj", "--tensorflow-json", dest="tensorflow_json", type=str, \
                                  help="""<str> A JSON file for the operator set to dump saved_model data on CPU; 
        required for CPU dumps. Default: None""")

        parser.set_defaults(func=DumpCommand.execute)

    @staticmethod
    def execute(args):
        args.current_time = get_current_time(used_for_log=False)
        args.logger = MsitLogger(args.log_level)
        print("Executing dump with parameters:", args)
