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
import json
import argparse
from enum import Enum
import sqlite3
import pandas as pd
import psutil


class ReqStatus(Enum):
    WAITING = 0
    PENDING = 1
    RUNNING = 2
    SWAPPED = 3
    RECOMPUTE = 4
    SUSPENDED = 5
    END = 6
    STOP = 7
    PREFILL_HOLD = 8


cpu_frequency = None
SYS_TS = psutil.boot_time()


def check_input_path_valid(path):
    if not os.path.exists(path):
        raise argparse.ArgumentTypeError(f"Path does not exist: {path}")
    if not os.path.isdir(path):
        raise argparse.ArgumentTypeError(f"Path is not a valid directory: {path}")
    if '..' in path or path.startswith('/'):
        raise argparse.ArgumentTypeError(f"Path contains illegal characters: {path}")
    return path


def check_output_path_valid(path):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        os.makedirs(path)
    if not os.access(path, os.W_OK):
        raise argparse.ArgumentTypeError(f"Output path is not writable: {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input',
        type=check_input_path_valid,
        dest='db_path',
        help='Path to the folder containing profile data.')
    parser.add_argument(
        '--output',
        type=check_output_path_valid,
        default=os.getcwd(),
        help='Output file path to save results.')

    args = parser.parse_args()
    return args.db_path, args.output


def find_config_files(folder_path):
    config_path = None
    info_path = None
    for root, _, files in os.walk(folder_path):
        for filename in files:
            if filename == 'host_start.log':
                config_path = os.path.join(root, filename)
            if filename == 'info.json':
                info_path = os.path.join(root, filename)
    if config_path is None or info_path is None:
        raise ValueError(f"Failed to get 'host_start.log' or 'info.json' from {folder_path}, please check.")
    return config_path, info_path


def get_start_cnt(folder_path):
    sys_start_cnt = 0
    cpu_start_cnt = 0
    config_path, _ = find_config_files(folder_path)
    with open(config_path, 'r') as f:
        for line in f:
            if "cntvct:" in line:
                sys_start_cnt = int(line.strip().split(": ")[1])
            elif "clock_monotonic_raw:" in line:
                cpu_start_cnt = int(line.strip().split(": ")[1])
    if sys_start_cnt == 0 or cpu_start_cnt == 0:
        raise ValueError(f"Failed to find 'cntvct' or 'clock_monotonic_raw' in {config_path}, please check.")
    return sys_start_cnt, cpu_start_cnt


def get_default_freq(folder_path):
    global cpu_frequency
    _, info_path = find_config_files(folder_path)
    file_description = os.open(info_path, os.O_RDONLY)
    with os.fdopen(file_description, 'r') as info:
        data = json.load(info)
        if 'CPU' not in data or not isinstance(data['CPU'], list) or len(data['CPU']) == 0:
            raise ValueError(f"Invalid or missing 'CPU' data in {info_path}.")
        cpu_data = data['CPU'][0]
        cpu_frequency = cpu_data.get('Frequency', None)
        if cpu_frequency is None:
            raise KeyError(f"Missing 'Frequency' value in 'CPU' data.")
        cpu_frequency = float(cpu_frequency) * 1000 * 1000


def load_data_from_database(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM MsprofTxEx
    """)

    all_data = cursor.fetchall()
    columns = [description[0] for description in cursor.description]
    all_data_df = pd.DataFrame(all_data, columns=columns)
    conn.close()
    return all_data_df


def extract_span_info_from_message(message, mark_id):
    span_id = str(mark_id)
    if message.startswith('span') and '|' in message and '=' in message:
        span_part = message.split("|")[0]
        span_id = span_part.split("=")[1]
        message = message.split("|")[1]
        return span_id, message
    return span_id, message


def concat_data_from_folder(folder_path):
    full_df = pd.DataFrame()

    def merge_message(series):
        series_merge = series.sort_values("mark_id")
        series_merge.iloc[0, series_merge.columns.get_loc("message")] = "".join(series_merge["message"])
        return series_merge.iloc[0]

    for root, _, files in os.walk(folder_path):
        for filename in files:
            if filename == 'msproftx.db':
                db_path = os.path.join(root, filename)
                data_df = load_data_from_database(db_path)

                data_df[["span_id", "message"]] = (data_df[["mark_id", "message"]].apply(
                    lambda x: pd.Series(extract_span_info_from_message(x["message"], x["mark_id"])), axis=1
                ))
                data_df = data_df.groupby("span_id").apply(merge_message, include_groups=False)

                full_df = pd.concat([full_df, data_df], ignore_index=True)
    if full_df.empty:
        raise ValueError(f"No valid database found in {folder_path}, please check.")
    full_df = full_df.sort_values(by='start_time', ascending=True).reset_index(drop=True)
    return full_df


def convert_syscnt_to_ts(cnt, start_cnt):
    global cpu_frequency
    return (SYS_TS + ((cnt - start_cnt) / cpu_frequency)) * 1000


def convert_message_to_json(message):
    if message.startswith('{') and message.endswith('}'):
        return json.loads(message)
    else:
        message = '{' + message[:-1] + '}'
        return json.loads(message)


def extract_ids_from_reslist(message, rid_map):
    res_list = message.get('resList', None)
    rid = []
    token_id = []
    if res_list:
        for req in res_list:
            rid.append(rid_map.get(req.get('rid', None), req.get('rid', None)))
            token_id.append(req.get('iter', None))
        if len(res_list) > 1:
            return ','.join(rid), ','.join(token_id)
        elif rid and token_id:
            return str(rid[0]), str(token_id[0])
    return res_list, res_list


def extract_rid(message, rid_map):
    rid_from_message = message.get('rid', None)
    if rid_from_message is not None:
        return str(rid_map.get(rid_from_message, rid_from_message))

    rid_from_reslist, _ = extract_ids_from_reslist(message, rid_map)
    if rid_from_reslist is not None:
        return rid_from_reslist
    else:
        return rid_from_message


def extract_batch_type(message, rid_map):
    _, token_id = extract_ids_from_reslist(message, rid_map)
    if token_id is None:
        return token_id
    token_list = token_id.split(',') if isinstance(token_id, str) else [token_id]
    if all(token == '0' for token in token_list):
        return 'Prefill'
    elif '0' in token_list and len(set(token_list)) > 1:
        return 'Prefill, Decode'
    else:
        return 'Decode'


def get_state_name_by_value(value):
    if value is not None:
        try:
            return ReqStatus(value).name
        except ValueError:
            return str(value)
    else:
        raise ValueError("Failed to get ReqState since new_value is None.")


def find_during_time_by_span_id(all_data_df):
    all_data_df['during_time'] = all_data_df['end_time'] - all_data_df['start_time']
    return all_data_df


def data_convert(all_data_df, sys_start_cnt):
    all_data_df['start_time'] = convert_syscnt_to_ts(all_data_df['start_time'], sys_start_cnt)
    all_data_df['end_time'] = convert_syscnt_to_ts(all_data_df['end_time'], sys_start_cnt)
    all_data_df['message'] = all_data_df['message'].apply(lambda x: convert_message_to_json(x))
    all_data_df['type'] = all_data_df['message'].apply(lambda x: x.get("type"))
    rid_link_map = {x.get("from"): x.get("to") for x in all_data_df[all_data_df["type"] == 3]["message"]}
    all_data_df['rid'] = all_data_df['message'].apply(lambda x: extract_rid(x, rid_link_map))
    all_data_df['batch_type'] = all_data_df['message'].apply(lambda x: extract_batch_type(x, rid_link_map))
    all_data_df['name'] = all_data_df['message'].apply(lambda x: x.get('name', None))
    all_data_df.loc[all_data_df['name'] == 'ReqState', 'name'] = (
        all_data_df.loc[all_data_df['name'] == 'ReqState', 'message'].apply(
            lambda x: get_state_name_by_value(x.get('new_value', None))))
    all_data_df = find_during_time_by_span_id(all_data_df)
    return all_data_df


def load_cpu_data_from_database(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
            SELECT *
            FROM CpuUsage
            WHERE cpu_no == 'Avg'
        """)

    cpu_data = cursor.fetchall()
    columns = [description[0] for description in cursor.description]
    cpu_data_df = pd.DataFrame(cpu_data, columns=columns)
    conn.close()
    return cpu_data_df


def find_cpu_data_from_folder(folder_path):
    cpu_data_df = pd.DataFrame()
    for root, _, files in os.walk(folder_path):
        for filename in files:
            if filename == 'host_cpu_usage.db':
                db_path = os.path.join(root, filename)
                cpu_data_df = load_cpu_data_from_database(db_path)
    if cpu_data_df.empty:
        raise ValueError(f"No valid cpu database found in {folder_path}, please check.")
    cpu_data_df = cpu_data_df.sort_values(by='start_time', ascending=True).reset_index(drop=True)
    return cpu_data_df


def read_cpu_data_from_db(db_path, cpu_start_cnt):
    cpu_data_df = find_cpu_data_from_folder(db_path)
    cpu_data_df['start_time'] = convert_syscnt_to_ts(cpu_data_df['start_time'], cpu_start_cnt)
    cpu_data_df['end_time'] = convert_syscnt_to_ts(cpu_data_df['end_time'], cpu_start_cnt)
    return cpu_data_df


def parse_data_from_db(db_path):
    sys_start_cnt, cpu_start_cnt = get_start_cnt(db_path)
    get_default_freq(db_path)
    all_data_df = concat_data_from_folder(db_path)
    cpu_data_df = read_cpu_data_from_db(db_path, cpu_start_cnt)
    all_data_df = data_convert(all_data_df, sys_start_cnt)
    return all_data_df, cpu_data_df


def save_data_to_database(db_path, output_path):
    all_data_df, _ = parse_data_from_db(db_path)
    # Change 'message' column to the database compatible format
    all_data_df['message'] = all_data_df['message'].apply(lambda x: json.dumps(x))

    output_db_path = os.path.join(output_path, f'profiling_parsed_data.db')
    conn = sqlite3.connect(output_db_path)
    all_data_df.to_sql('ParsedMsprofTxEx', conn, if_exists='replace', index=False)
    conn.close()


def main():
    db_path, output_path = parse_args()
    save_data_to_database(db_path, output_path)


if __name__ == '__main__':
    main()
