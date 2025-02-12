# -*- coding: utf-8 -*-
# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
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
import logging
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill

from msquickcmp.common import utils

RED = "FFFF0000"


def highlight_rows_in_excel(wb, index_list):
    """
    Highlights the rows of the specified index
    """
    ws = wb.active
    red_fill = PatternFill(start_color=RED, end_color=RED, fill_type="solid")
    for idx in index_list:
        try:
            rows = ws.iter_rows(min_row=idx + 2, max_row=idx + 2) 
            row = next(rows)
            for cell in row:
                if pd.isna(cell.value):
                    cell.value = "NaN"
                cell.fill = red_fill
        except Exception as e:
            utils.logger.error(f"Unable to set background color for index {idx}: {e}")


def csv_to_excel_with_highlight(file_path, index_list):
    """
    Read a CSV or XLSX file with the rows of the specified index highlighted

    Parameter:
        file_path (str): CSV or XLSX file path
        index_list (list): list of row indexes that need to be highlighted
    """
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    dir_name = os.path.dirname(file_path)

    if file_path.endswith('.csv'):
        excel_file_path = os.path.join(dir_name, base_name + ".xlsx")
        df = pd.read_csv(file_path)
        df.to_excel(excel_file_path, index=False, na_rep="NaN")
        wb = load_workbook(excel_file_path)
        highlight_rows_in_excel(wb, index_list)
        wb.save(excel_file_path)
        os.remove(file_path)
    elif file_path.endswith(('.xlsx', '.xls')):
        wb = load_workbook(file_path)
        highlight_rows_in_excel(wb, index_list)
        wb.save(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")



def find_error_rows(file_path):
    """
    Locate the anomalous data rows in CSV or XLSX that 
    need to be highlighted, and return the index of those rows.

    Parameter:
        file_path (str): CSV or XLSX file path

    return:
        a list of row indexes that match the exception criteria.
    """
    ignore_optype = ['Data', 'TransData', 'PartitionCall']

    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

    mask_ignore_optype = ~df['OpType'].isin(ignore_optype)
    mask_not_nan = ~pd.isna(df['CosineSimilarity'])
    mask_anomaly_conditions = (
        (df['CosineSimilarity'] < 0.99) |
        (df['RelativeEuclideanDistance'] > 0.05) |
        (df['KullbackLeiblerDivergence'] > 0.005) |
        (df['RootMeanSquareError'] > 1.0) |
        (df['MeanRelativeError'] > 1.0)
    )
    combined_mask = mask_ignore_optype & mask_not_nan & mask_anomaly_conditions
    error_row_index = df[combined_mask].index.tolist()
    return error_row_index


def process_all_csv_and_xlsx_files(args):
    """
    Iterate through all CSV and XLSX files in the args.out_path 
    directory and call the find_error_rows function on each file.

    """
    output_dir = args.out_path
    if not os.path.isdir(output_dir):
        raise ValueError(f"The specified directory {output_dir} does not exist.")

    for root, _, files in os.walk(output_dir):
        for file_name in files:
            if file_name.endswith(('.csv', '.xlsx')):
                file_path = os.path.join(root, file_name)
                error_row_index = find_error_rows(file_path)
                csv_to_excel_with_highlight(file_path, error_row_index)