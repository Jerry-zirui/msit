# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
import argparse
import os

from pathlib import Path

from ascend_utils.common.security import get_valid_write_path, get_valid_read_path
from msmodelslim.infra.practice_manager import NaiveQuantization, supported_quant_types
from msmodelslim.tools import logger as msmodelslim_logger
from msmodelslim.app.naive_quantization.quantization import Quantization as quant_backend


def parse_args():
    parser = argparse.ArgumentParser(description="Model Quantization Configuration Tool")

    # Required arguments
    parser.add_argument('--model_type', required=True,
                        help="Type of model to quantize (e.g. 'llama', 'qwen')")
    parser.add_argument('--model_path', required=True, type=str,
                        help="Path to the original model")
    parser.add_argument('--save_path', required=True, type=str,
                        help="Path to save quantized model")
    parser.add_argument('--device', default='npu', choices=['npu', 'cpu'],
                        help="Target device type for quantization")

    # Optional arguments
    parser.add_argument('--config_path', type=str,
                        help="Explicit path to quantization config file")
    parser.add_argument('--quant_type', choices=supported_quant_types,
                        help="Type of quantization to apply")

    return parser.parse_args()


class NaiveQuantizationCLI:
    def __init__(self):
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        practice_lab_dir = os.path.abspath(os.path.join(cur_dir, '../../practice_lab'))
        practice_lab_dir = get_valid_read_path(practice_lab_dir, is_dir=True)
        self.config_dir = Path(practice_lab_dir)

        self.naive_quantizer = NaiveQuantization(self.config_dir)

    def run_quantization(self, args=None):
        if args is None:
            args = parse_args()

        try:
            # Get best configuration
            best_config = self.naive_quantizer.get_best_practice(
                model_type=args.model_type,
                config_path=args.config_path,
                quant_type=args.quant_type,
                device_type=args.device,
                model_path=args.model_path,
                save_path=args.save_path
            )

            quant_example = quant_backend()
            quant_example.quant_process(best_config)
            return best_config

        except ValueError as e:
            msmodelslim_logger.logger_error(f"Error: {e}")
            return None


def main(args=None):
    cli = NaiveQuantizationCLI()
    cli.run_quantization(args)


if __name__ == "__main__":
    # Initialize with default practice database
    main()
