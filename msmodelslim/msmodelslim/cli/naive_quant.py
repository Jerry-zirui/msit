import argparse

from ascend_utils.common.security import get_valid_write_path, get_valid_read_path
from msmodelslim.utils.practice_database import PracticeDatabase
from msmodelslim.infra.practice_manager import NaiveQuantization, supported_quant_types
from msmodelslim import logger as msmodelslim_logger
from msmodelslim.msmodelslim.app.naive_quantization.quantization import quantization as quant_backend

class NaiveQuantizationCLI:
    def __init__(self, practice_entity: PracticeDatabase):
        self.naive_quantizer = NaiveQuantization(practice_entity)
        
    def parse_args(self):
        parser = argparse.ArgumentParser(description="Model Quantization Configuration Tool")
        
        # Required arguments
        parser.add_argument('--model_type', required=True, 
                         help="Type of model to quantize (e.g. 'llama', 'qwen')")
        parser.add_argument('--model_path', required=True, type=str,
                         help="Path to the original model")
        parser.add_argument('--save_path', required=True, type=str,
                         help="Path to save quantized model")
        parser.add_argument('--device_type', default='npu', choices=['npu', 'cpu'],
                         help="Target device type for quantization")
        # --device_map

        # Optional arguments
        parser.add_argument('--config_path', type=str, 
                         help="Explicit path to quantization config file")
        parser.add_argument('--quantType', choices=supported_quant_types,
                         help="Type of quantization to apply")

        return parser.parse_args()

    def run_quantization(self):
        args = self.parse_args()
        
        # Validate paths
        args.model_path = get_valid_read_path(args.model_path)
        args.save_path = get_valid_write_path(args.save_path)
        
        try:
            # Get best configuration
            best_config = self.naive_quantizer.get_best_practice(
                model_type=args.model_type,
                config_path=args.config_path,
                quant_type=args.quantType,
                device_type=args.device_type,
                model_path=args.model_path,
                save_path=args.save_path
            )
            
            quant_example = quant_backend()
            quant_example.quant_process(best_config)
            return best_config
            
        except ValueError as e:
            msmodelslim_logger.error(f"Error: {e}")
            return None


if __name__ == "__main__":
    # Initialize with default practice database
    practice_db = PracticeDatabase(config_path="../practice_lab/")
    cli = NaiveQuantizationCLI(practice_db)
    cli.run_quantization()
