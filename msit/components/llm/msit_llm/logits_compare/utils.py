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

import torch
import pandas as pd
from random import Random
from datetime import datetime, timedelta, timezone

from msit_llm.common.log import logger

MSIT_BAD_CASE_FOLDER_NAME = 'msit_bad_case'

def get_timestamp():
    cst_timezone = timezone(timedelta(hours=8))
    current_time = datetime.now(cst_timezone)
    return current_time.strftime("%Y%m%d%H%M%S")

def check_npu() -> bool:
    logger.debug("Check NPU environment")
    try:
        ret = subprocess.run('npu-smi info', shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if ret.returncode == 0:
            return True
        else:
            logger.error("NPU is not available, please check")
            raise RuntimeError
    except FileNotFoundError:
        return False

def check_gpu() -> bool:
    logger.debug("Check GPU environment")
    try:
        ret = subprocess.run('nvidia-smi', shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if process.returncode != 0:
        logger.error('Failed to execute command:%s' % " ".join(cmd))
        raise RuntimeError

def l1_norm(golden_data: torch.Tensor, my_data: torch.Tensor):
    '''
    Function: compare algorithms
    '''
    if golden_data.abs().sum() == 0 and my_data.abs().sum() == 0:
        return 0, ''
    elif my_data.abs().sum() == 0:
        return 1, ''
    else:
        result = golden_data.abs().sum() / my_data.abs().sum() - 1
        return result, ''
