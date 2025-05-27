import argparse

from msmodelslim.cli.naive_quant.naive_quant import main as quant_main
from msmodelslim.infra.practice_manager import supported_quant_types

FAQ_HOME = "gitee repo: Ascend/msit/msmodelslim, wiki"
MIND_STUDIO_LOGO = "[Powered by MindStudio]"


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
                              help="Type of model to quantize (e.g. 'llama', 'qwen')")
    quant_parser.add_argument('--model_path', required=True, type=str,
                              help="Path to the original model")
    quant_parser.add_argument('--save_path', required=True, type=str,
                              help="Path to save quantized model")
    quant_parser.add_argument('--device', default='npu', choices=['npu', 'cpu'],
                              help="Target device type for quantization")
    quant_parser.add_argument('--config_path', type=str,
                              help="Explicit path to quantization config file")
    quant_parser.add_argument('--quant_type', choices=supported_quant_types,
                              help="Type of quantization to apply")

    args = parser.parse_args()

    if args.command == 'quant':
        quant_main(args)
    else:
        # 可扩展其他组件
        parser.print_help()


if __name__ == '__main__':
    main()
