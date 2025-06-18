# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import argparse
import os
from pathlib import Path

from msmodelslim.app import QuantType, DeviceType, EvaluationDatasetType
from msmodelslim.utils.safe_utils import cmd_bool
from .auto_tuning.__main__ import main as tune_main
from .naive_quantization.__main__ import main as quant_main

FAQ_HOME = "gitee repo: Ascend/msit/msmodelslim, wiki"
MIND_STUDIO_LOGO = "[Powered by MindStudio]"


def cmd_path(cmd_arg):
    path = Path(cmd_arg)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"Invalid path: {path}. Path does not exist.")
    return path


def cmd_new_path(cmd_arg):
    path = Path(cmd_arg)
    if not path.parent.exists():
        raise argparse.ArgumentTypeError(f"Invalid path: {path}. Parent path does not exist.")
    return path


def cmd_demand(cmd_arg):
    for value in cmd_arg.split(','):
        if ':' not in value:
            raise argparse.ArgumentTypeError(
                f"Invalid demand format: {value}. Expected format: dataset_name:satisfing_error")
        dataset_name, demand_value = value.split(':', 1)
        if dataset_name not in EvaluationDatasetType.values():
            raise argparse.ArgumentTypeError(
                f"Invalid dataset name: {dataset_name}. Expected one of: {', '.join(EvaluationDatasetType.values())}")
        try:
            float(demand_value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid satisfing_error value: {demand_value}. Expected a float.")
        if float(demand_value) < 0 or float(demand_value) > 100:
            raise argparse.ArgumentTypeError(
                f"Invalid satisfing_error value: {demand_value}. Expected a float between 0 and 100.")
    return {EvaluationDatasetType(value.split(':', 1)[0]): float(value.split(':', 1)[1]) for value in
            cmd_arg.split(',')}


def main():
    parser = argparse.ArgumentParser(prog='msmodelslim',
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     description=f"MsModelSlim(MindStudio Model-Quantization Tools), "
                                                 f"{MIND_STUDIO_LOGO}.\n"
                                                 "Providing functions such as model quantization and compression "
                                                 "based on Ascend.\n"
                                                 f"For any issue, refer FAQ first: {FAQ_HOME}")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Quant command
    quant_parser = subparsers.add_parser('quant', help='Model quantization')
    quant_parser.add_argument('--model_type', required=True,
                              help="Type of model to quantize (e.g. 'Qwen2.5-7B-Instruct', 'Qwen-QwQ-32B')")
    quant_parser.add_argument('--model_path', required=True, type=cmd_path,
                              help="Path to the original model")
    quant_parser.add_argument('--save_path', required=True, type=cmd_new_path,
                              help="Path to save quantized model")
    quant_parser.add_argument('--device', type=DeviceType, default=DeviceType.NPU, choices=DeviceType,
                              help="Target device type for quantization")
    quant_parser.add_argument('--config_path', type=cmd_path,
                              help="Explicit path to quantization config file")
    quant_parser.add_argument('--quant_type', type=QuantType, choices=QuantType,
                              help="Type of quantization to apply")
    quant_parser.add_argument('--trust_remote_code', type=cmd_bool, default=False,
                              help="Trust custom code (bool type, must be True or False). "
                              "Please ensure the security of the loaded custom code file.")
    quant_parser.add_argument('--customer_practice', type=cmd_path, default=os.getcwd(),
                              help="Path to the customer practice directory")

    # Auto-tuning command
    auto_tuning_parser = subparsers.add_parser('tune', help='Auto tuning')
    auto_tuning_parser.add_argument('--template_name', required=True, type=str,
                                    help="Name of the template to use")
    auto_tuning_parser.add_argument('--model_name', required=True, type=str,
                                    help="Name of the model to use")
    auto_tuning_parser.add_argument('--model_path', required=True, type=cmd_path,
                                    help="Path to the original model")
    auto_tuning_parser.add_argument('--demand', type=cmd_demand, default={EvaluationDatasetType.BOOLQ: 0.01},
                                    help="Demand of the model to use")
    auto_tuning_parser.add_argument('--save_dir', type=cmd_new_path,
                                    help="Path to save the quantized model")
    auto_tuning_parser.add_argument('--device', type=DeviceType, default=DeviceType.NPU, choices=DeviceType,
                                    help="Target device type for quantization")
    auto_tuning_parser.add_argument('--trust_remote_code', type=cmd_bool, default=False,
                                    help="Trust custom code. Please ensure the security of the loaded custom code file.")
    auto_tuning_parser.add_argument('--customer_practice', type=cmd_path, default=os.getcwd(),
                                    help="Path to the customer practice directory")

    args = parser.parse_args()

    if args.command == 'quant':
        quant_main(args)
    elif args.command == 'tune':
        tune_main(args)
    else:
        # 可扩展其他组件
        parser.print_help()


if __name__ == '__main__':
    main()
