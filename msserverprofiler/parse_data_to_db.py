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
import sqlite3

from parse_data_to_trace import parse_args, get_start_cnt, get_default_freq, concat_data_from_folder, data_convert


def parse_data_from_db(db_path):
    sys_start_cnt, _ = get_start_cnt(db_path)
    get_default_freq(db_path)
    all_data_df = concat_data_from_folder(db_path)
    all_data_df = data_convert(all_data_df, sys_start_cnt)
    return all_data_df


def save_data_to_database(db_path, output_path):
    all_data_df = parse_data_from_db(db_path)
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
