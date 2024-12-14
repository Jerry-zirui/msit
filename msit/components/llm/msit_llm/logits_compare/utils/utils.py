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

import pandas as pd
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

def save_compare_reault_to_csv(gathered_row_data, output_path=".", columns=CSV_GOLDEN_HEADER):
    try:
        os.makedirs(output_path, exist_ok=True)
    except OSError:
        logger.error("cannot create file directory under output path, please check it!")

    cur_time = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d%H%M%S')
    csv_save_path = os.path.join(output_path, f"msit_cmp_report_{cur_time}.csv")

    data_frame = pd.DataFrame(gathered_row_data, columns=columns)
    data_frame.fillna(value="", inplace=True)
    data_frame.dropna(axis=0, how="all", inplace=True)
    data_frame.to_csv(csv_save_path, index=False)
    logger.info(f"Saved comparing results: {csv_save_path}")
    return csv_save_path
