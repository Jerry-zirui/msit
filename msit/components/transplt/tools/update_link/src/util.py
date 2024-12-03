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

import pandas as pd

from .logger import logger


def check_permission(file):
    if not os.path.exists(file):
        logger.error(f"path: {file} not exist, please check if file or dir is exist")
        return False
    if os.path.islink(file):
        logger.error(f"path :{file} is a soft link, not supported, please import file(or directory) directly")
        return False
    return True


def open_excel(excel_path):
    try:
        excel = pd.ExcelWriter(excel_path, engine="openpyxl", mode='a', if_sheet_exists='overlay')
    except ValueError:
        excel = pd.ExcelWriter(excel_path, engine="openpyxl", mode='a', if_sheet_exists='replace')
    return excel
