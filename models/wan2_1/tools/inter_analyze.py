import argparse
import ast
import json
import os
import re

import ijson
import numpy as np
import pandas as pd

from gen_csv import Generator
from load_file import FileReader
from parse_profile import ProfileParser


class PerformanceAnalyzer:
    def __init__(self, file_path, output_path=None):
        csv_file = FileReader(file_path)
        processed_csv = ProfileParser((csv_file.file, csv_file.batch, csv_file.json))
        # 如果指定了输出路径，使用它
        if output_path:
            # 确保目录存在
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            # 修改Generator类以接受输出路径参数
            Generator((processed_csv.file, processed_csv.batch), output_path=output_path)
        else:
            Generator((processed_csv.file, processed_csv.batch))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='推理拆解工具')
    parser.add_argument('--data-path', required=True, help='性能分析数据的输入路径')
    parser.add_argument('--output-path', help='输出Excel文件的路径')

    args = parser.parse_args()

    # 运行分析器
    analyzer = PerformanceAnalyzer(args.data_path, args.output_path)

    # python infer_analyze.py --data-path="" --output-path=""
