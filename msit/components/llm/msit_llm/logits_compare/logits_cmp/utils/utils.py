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
import argparse
import subprocess

from random import Random
from datetime import datetime, timedelta, timezone

from utils.log import logger

MSIT_BAD_CASE_FOLDER_NAME = 'msit_bad_case'

def get_timestamp():
    cst_timezone = timezone(timedelta(hours=8))
    current_time = datetime.now(cst_timezone)
    return current_time.strftime("%Y%m%d%H%M%S")


def check_int_args_max_limit(args):
    pass

def check_valid_args(args):

    return True

def check_npu() -> bool:
    try:
        ret = subprocess.run(['npu-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if ret.returncode == 0:
            return True
        else:
            logger.error("NPU is not available, please check")
            raise RuntimeError
    except FileNotFoundError:
        return False

def check_gpu() -> bool:
    try:
        ret = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if ret.returncode == 0:
            return True
        else:
            logger.error("GPU is not available, please check")
            raise RuntimeError
    except FileNotFoundError:
        return False

def execute_command(cmd, info_need=True):
    if info_need:
        logger.info('Execute command:%s' % " ".join(cmd))
    process = subprocess.Popen(cmd, shell=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if process.returncode != 0:
        logger.error('Failed to execute command:%s' % " ".join(cmd))
        raise RuntimeError

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run_mode",
        "-rm",
        required=True,
        choices=["dump", "compare"],
        help="The mode contains: \
            (1) bad case analyze and NPU dump or only dump with input bad case list\
            (2) bad case analyze and GPU dump or only dump with input bad case list\
            (3) compare logits with input NPU logits and GPU logits"
    )
    parser.add_argument(
        "--gpu_result_path",
        "-gp",
        type=str,
        help="The path of the results of GPU inference"
    )
    parser.add_argument(
        "--npu_result_path",
        "-np",
        type=str,
        help="The path of the results of NPU inference"
    )
    parser.add_argument(
        "--gpu_run_script",
        "-gs",
        type=str,
        default=None,
        help="The path of the script for running GPU inference"
    )
    parser.add_argument(
        "--npu_run_script",
        "-ns",
        type=str,
        default=None,
        help="The path of the script for running NPU inference"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default=None,
        help="dataset of inference"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Inference data output path"
    )
    parser.add_argument(
        "--bad_case_list",
        "-bc",
        type=str,
        default=None,
        help="The bad case list"
    )
    parser.add_argument(
        "--token_length",
        "-tl",
        type=int,
        default=5,
        help="The number of tokens for dump"
    )
    parser.add_argument(
        "--gpu_logits_path",
        "-gl",
        type=str,
        required=True,
        help="The path of the logits which dump from GPU"
    )
    parser.add_argument(
        "--npu_logits_path",
        "-nl",
        type=str,
        required=True,
        help="The path of the logits which dump from NPU"
    )
    parser.add_argument(
        "--cosine_similarity",
        "-cs",
        type=float,
        default=0.999,
        help="Metric value of cosine similarity"
    )
    parser.add_argument(
        "--KL_divergence",
        "-kl",
        type=str,
        default="FP16",
        help="Metric value of KL divergence"
    )
    parser.add_argument(
        "--L1_Norm",
        "-l1",
        type=float,
        default=0.01,
        help="Metric value of L1_Norm"
    )
    comparison_args = parser.parse_args()

    return comparison_args