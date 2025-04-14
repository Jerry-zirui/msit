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
import pandas as pd

from ms_service_profiler.exporters.base import ExporterBase
from ms_service_profiler.exporters.utils import save_dataframe_to_csv
from ms_service_profiler.utils.log import logger

from .utils import NAME_LIST, postprocess_framework_df, get_filter_df
from .utils import get_batch_framework, get_statistics_data


def process_decode(framework_df, batch_size, batch_num):
    # 划分组
    groups = framework_df.groupby((framework_df['name'] == 'batchFrameworkProcessing').cumsum())

    filtered_groups = []
    for _, group in groups:
        if group['name'].iloc[0] == 'batchFrameworkProcessing' and \
           (int)(group['batch_size'].iloc[0]) == batch_size and \
           group['batch_type'].iloc[0] == 'Decode':
            filtered_groups.append(group)
    len_filter_groups = len(filtered_groups)
    if len_filter_groups == 0:
        logger.warning(f"Decode: no batchFrameworkProcessing with batch_size {batch_size}")
        return pd.DataFrame()

    filtered_groups = [group for group in filtered_groups]
    sorted_groups = sorted(filtered_groups, key=lambda group: group.shape[0], reverse=True)
    len_sorted_groups = len(sorted_groups)
    cacl_num = len_sorted_groups if len_sorted_groups <= batch_num else batch_num
    concat_df = pd.DataFrame()
    empty_row = pd.DataFrame(index=[0])
    # 将所有结果合并
    for i in range(cacl_num):
        cur_df = get_batch_framework(sorted_groups[i], 'Decode')
        cur_df = cur_df.sort_values(by='start_time(microsecond)')
        post_event_pairs = [
            ('continueBatching', 'AllTime'),
        ]
        cur_df = postprocess_framework_df(cur_df, post_event_pairs, 'Decode')
        concat_df = pd.concat([concat_df, empty_row, cur_df], ignore_index=True)
    return concat_df


def get_batch_all_time(framework_df):
    new_rows = []
    current_events = framework_df[
        (framework_df['name'] == 'batchFrameworkProcessing') & 
        (framework_df['batch_type'] == 'Decode') & 
        (framework_df['token_id_list'].apply(lambda x: x is not None and None not in x))].copy()
    len_current = len(current_events)
    if len_current < 2:
        logger.warning("The length of batchFrameworkProcessing is less two")
        return framework_df
    # 补充插入AllTime行
    for i in range(len_current - 2):
        current_row = current_events.iloc[i]
        next_row = current_events.iloc[i + 1]
        during_time = next_row['start_time(microsecond)'] - current_row['start_time(microsecond)']

        all_time_row = {
                'name': 'AllTime',
                'start_time(microsecond)': next_row['start_time(microsecond)'],
                'during_time(microsecond)': during_time,
                'start_datetime': current_row['start_datetime'],
                'end_datetime': next_row['start_datetime'],
            }

        # 将 'AllTime' 行添加到新行列表
        new_rows.append(all_time_row)

    new_df = pd.DataFrame(new_rows)
    result_df = pd.concat([framework_df, new_df], ignore_index=True)
    result_df = result_df.sort_values(by=['start_time(microsecond)', 'name']).reset_index(drop=True)

    return result_df


class ExporterDecode(ExporterBase):
    name = "decode_data"
 
    @classmethod
    def initialize(cls, args):
        cls.args = args
 
    @classmethod
    def export(cls, data) -> None:
        output = cls.args.output_path
        log_level = cls.args.log_level
        batch_size = cls.args.decode_batch_size
        batch_num = cls.args.decode_number
        df = data.get('tx_data_df')
        if log_level == 'debug':
            save_dataframe_to_csv(df, output, 'all_decode.csv')
        if df is None:
            logger.error("The data is empty, please check")
            return
        try:
            framework_df = df[df['name'].isin(NAME_LIST)]
            framework_df = framework_df[['name', 'during_time', 'pid', 'tid', 'start_time',  \
                                         'end_time', 'start_datetime', 'end_datetime', 'batch_type', \
                                         'batch_size', 'rid_list', 'token_id_list']]
            framework_df = framework_df.rename(columns={
                'start_time': 'start_time(microsecond)',
                'end_time': 'end_time(microsecond)',
                'during_time': 'during_time(microsecond)'
            })
        except KeyError as e:
            logger.warning(f"Field '{e.args[0]}' not found in msproftx.db.")
        filter_df = get_filter_df(framework_df, 'Decode')
        add_all_time_df = get_batch_all_time(filter_df)
        framework_df = process_decode(add_all_time_df, batch_size, batch_num)
        if log_level == 'debug':
            save_dataframe_to_csv(add_all_time_df, output, "decode1.csv")
            save_dataframe_to_csv(framework_df, output, f"decode_{batch_num}.csv")
        framework_df = get_statistics_data(framework_df, 'batchFrameworkProcessing')
        if not framework_df.empty:
            save_dataframe_to_csv(framework_df, output, "decode.csv")
        logger.info("Export decode data successfully.")
