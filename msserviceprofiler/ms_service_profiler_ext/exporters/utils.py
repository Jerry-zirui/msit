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
from ms_service_profiler.utils.log import logger


EVENT_PAIRS = [
    ('batchFrameworkProcessing', 'preprocessBatch'),
    ('preprocessBatch', 'serializeExcueteMessage'),
    ('serializeExcueteMessage', 'deserializeExecuteRequestsForInfer'),
    ('grpcWriteToSlave', 'deserializeExecuteRequestsForInfer'),
    ('deserializeExecuteRequestsForInfer', 'convertTensorBatchToBackend'),
    ('convertTensorBatchToBackend', 'getInputMetadata'),
    ('getInputMetadata', 'preprocess'),
    ('getInputMetadata', 'prepareInputs'),
    ('prepareInputs', 'operatorExecute'),
    ('preprocess', 'forward'),
    ('forward', 'sample'),
    ('operatorExecute', 'sample'),
    ('postprocess', 'generateOutput'),
    ('generateOutput', 'processPythonExecResult'),
    ('deserializeExecuteResponse', 'saveoutAndContinueBatching'),
    ('grpcWriteToSlave', 'receiveInfer'),
]

SYNC_EVENT_PAIRS = [
    ('processBroadcastMessage', 'deserializeExecuteRequestsForInfer'),
    ('getInputMetadata', 'preprocess'),
    ('getInputMetadata', 'prepareInputs'),
    ('preprocess', 'forward'),
    ('forward', 'sample'),
    ('prepareInputs', 'operatorExecute'),
    ('operatorExecute', 'sample'),
    ('getInputMetadata', 'sample'),
    ('sample', 'postprocess'),
    ('postprocess', 'processPythonExecResult'),
]

FILTER_LIST = ['deserializeExecuteRequestsForInfer', 'deserializeExecuteResponse', 'convertTensorBatchToBackend', 
               'processPythonExecResult', 'serializeExcueteMessage', 'setInferBuffer', 'grpcWriteToSlave']

NAME_LIST = ['httpReq', 'encode', 'batchFrameworkProcessing', 'preprocessBatch', 'serializeExcueteMessage', 
             'setInferBuffer', 'grpcWriteToSlave', 'deserializeExecuteRequestsForInfer', 
             'convertTensorBatchToBackend', 'getInputMetadata', 'preprocess', 'forward', 'sample', 
             'postprocess', 'receiveInfer', 'prepareInputs', 'operatorExecute', 'generateOutput', 
             'processPythonExecResult', 'deserializeExecuteResponse', 'handleTaskExecution',
             'saveoutAndContinueBatching', 'continueBatching', 'decode', 'httpRes']


def get_event_pair_df(framework_df, name):
    new_rows = []
    # 遍历每个事件对
    for current_name, next_name in EVENT_PAIRS:
        # 收集当前事件的所有实例
        current_events = framework_df[framework_df['name'] == current_name].copy()
        len_current = len(current_events)
        if len_current == 0:
            logger.debug(f'{name}: No data named {current_name}')
            continue
        next_events = framework_df[framework_df['name'] == next_name].copy()
        len_next = len(next_events)
        if len_next == 0:
            logger.debug(f'{name}: No data named {next_name}')
            continue
        # 提取当前事件的pid，tid
        for i in range(len_current):
            cur_pid = current_events.iloc[i]['pid']
            cur_tid = current_events.iloc[i]['tid']
            if (current_name, next_name) in SYNC_EVENT_PAIRS:
                next_events_filter = next_events[(next_events['pid'] == cur_pid) & (next_events['tid'] == cur_tid)]
                if len(next_events_filter) == 0:
                    continue
                current_end = current_events.iloc[i]['end_time(microsecond)']
                next_start = next_events_filter.iloc[0]['start_time(microsecond)']
                if next_start < current_end:
                    continue
            else:
                next_events_filter = next_events[next_events['pid'] == cur_pid]
                if len(next_events_filter) == 0:
                    continue
                current_end = current_events.iloc[i]['end_time(microsecond)']
                next_start = next_events_filter.iloc[0]['start_time(microsecond)']
                if next_start < current_end:
                    continue
            # 创建新行
            new_row = {
                'name': f"Between-{current_name}-{next_name}",
                'during_time(microsecond)': next_start - current_end,
                'start_time(microsecond)': current_end,
                'end_time(microsecond)': next_start,
                'pid': current_events.iloc[i]['pid'],
                'tid': current_events.iloc[i]['tid'],
                'message': None,
                'mark_id': None,
                'start_datetime': None,
                'end_datetime': None,
                'batch_type': None,
                'batch_size': None
            }
            new_rows.append(new_row)

    # 将新行转换为 DataFrame
    new_df = pd.DataFrame(new_rows)

    # 合并原数据和新行，并按时间排序
    result_df = pd.concat([framework_df, new_df], ignore_index=True)
    result_df = result_df.sort_values(by='start_time(microsecond)').reset_index(drop=True)
    return result_df
    

def postprocess_framework_df(framework_df, post_event_pairs, name):
    filter_time = 50000
    post_event_pairs.append(('grpcWriteToSlave', 'receiveInfer'))
    if framework_df.empty:
        logger.warning(f'{name}: df is empty')
        return framework_df
    if name == 'Prefill':
        all_time_rows = framework_df[framework_df['name'] == 'AllTime']
        start_time = all_time_rows['start_time(microsecond)']
        end_time = all_time_rows['end_time(microsecond)']
        all_time_rows.loc[:, 'start_time(microsecond)'] = end_time
        all_time_rows.loc[:, 'end_time(microsecond)'] = start_time
        # 更新 framework_df 中的对应行
        framework_df.update(all_time_rows)
        if 'continueBatching' not in framework_df['name'].values:
            post_event_pairs.append(('deserializeExecuteResponse', 'httpRes'))
            if 'httpRes' not in framework_df['name'].values:
                post_event_pairs.append(('deserializeExecuteResponse', 'AllTime'))
    new_rows = []
    if 'preprocessBatch' not in framework_df['name'].values:
        post_event_pairs.append(('batchFrameworkProcessing', 'serializeExcueteMessage'))
    if 'continueBatching' not in framework_df['name'].values and name == 'Decode':
        post_event_pairs.append(('deserializeExecuteResponse', 'AllTime'))
    if 'generateOutput' not in framework_df['name'].values:
        post_event_pairs.append(('postprocess', 'processPythonExecResult'))
    # 遍历每个事件对
    for current_name, next_name in post_event_pairs:
        # 收集当前事件的所有实例
        current_events = framework_df[framework_df['name'] == current_name].copy()
        len_current = len(current_events)
        if len_current == 0:
            logger.debug(f'{name}: No data named {current_name}')
            continue
        next_events = framework_df[framework_df['name'] == next_name].copy()
        len_next = len(next_events)
        if len_next == 0:
            logger.debug(f'{name}: No data named {next_name}')
            continue
        current_end = current_events.iloc[0]['end_time(microsecond)']
        next_start = next_events.iloc[0]['start_time(microsecond)']
        # 创建新行
        new_row = {
            'name': f"Between-{current_name}-{next_name}",
            'during_time(microsecond)': next_start - current_end,
            'start_time(microsecond)': current_end,
            'end_time(microsecond)': next_start,
            'pid': current_events.iloc[0]['pid'],
            'tid': current_events.iloc[0]['tid'],
            'message': None,
            'mark_id': None,
            'start_datetime': None,
            'end_datetime': None,
            'batch_type': None,
            'batch_size': None
        }
        new_rows.append(new_row)
    new_df = pd.DataFrame(new_rows)
    specific_row = new_df[new_df['name'] == 'Between-batchFrameworkProcessing-serializeExcueteMessage']
    if (int)(specific_row['during_time(microsecond)'].iloc[0]) > filter_time:
        logger.debug(f'Prefill: time is large than filter_time, continue')
        return pd.DataFrame()
    framework_df = pd.concat([framework_df, new_df], ignore_index=True)
    framework_df = framework_df.sort_values(by=['start_time(microsecond)']).reset_index(drop=True)
    handletask_rows = framework_df[framework_df['name'] == 'handleTaskExecution']
    framework_df = framework_df[~framework_df.index.isin(handletask_rows.index)]  # 删除 'handleTaskExecution' 行
    handletask_rows = framework_df[framework_df['name'] == 'Between-grpcWriteToSlave-receiveInfer']
    framework_df = framework_df[~framework_df.index.isin(handletask_rows.index)]
    framework_df = pd.concat([framework_df, handletask_rows])
    framework_df['during_time(microsecond)'] = framework_df['during_time(microsecond)'] / 1000
    
    if 'prepareInputs' in framework_df['name'].values and 'operatorExecute' in framework_df['name'].values:
        delete_list = ['preprocess', 'forward', 'Between-getInputMetadata-preprocess', 
                       'Between-preprocess-forward', 'Between-forward-sample']
    else:
        delete_list = ['prepareInputs', 'operatorExecute', 'Between-getInputMetadata-prepareInputs', 
                       'Between-prepareInputs-operatorExecute', 'Between-operatorExecute-sample']

    framework_df = framework_df[~framework_df['name'].isin(delete_list)]
    return framework_df


def get_filter_rule_df(framework_df):
    serialize_execute_index = framework_df[framework_df['name'] == 'serializeExcueteMessage'].index
    if not serialize_execute_index.empty:
        serialize_execute_index = serialize_execute_index[-1]
        rows_to_drop = framework_df[(framework_df.index < serialize_execute_index) & \
                                    (framework_df['name'].isin(FILTER_LIST))].index
        framework_df = framework_df.drop(rows_to_drop)
    # 删除 'name' 为 'encode'、'httpReq'、'decode'、'httpRes' 的行
    filter_list = ['encode', 'httpReq', 'DecodeEnd', 'httpRes']
    framework_df = framework_df.drop(framework_df[framework_df['name'].isin(filter_list)].index) 
    return framework_df


def get_batch_framework(framework_df, name):
    if name == 'Prefill':
        framework_df = get_filter_rule_df(framework_df)
    framework_df = get_event_pair_df(framework_df, name)

    grouped_df = framework_df.groupby('name')
    sorted_groups = grouped_df.apply(lambda x: x.sort_values(by='during_time(microsecond)', ascending=False))
    if 'generateOutput' in grouped_df.groups:
        generate_output_pid = grouped_df.get_group('generateOutput')['pid'].iloc[0]
    else:
        sample_group = grouped_df.get_group('sample')
        last_sample_row = sample_group.tail(1)
        generate_output_pid = last_sample_row['pid'].values[0]
    result_df = sorted_groups[sorted_groups['pid'] == generate_output_pid]
    other_group = sorted_groups[sorted_groups['pid'] != generate_output_pid]
    other_group = other_group[~other_group['name'].isin(result_df['name'])]
    other_df = other_group.drop_duplicates(subset='name', keep='first')
    result_df = pd.concat([result_df, other_df])
    return result_df


def get_filter_df(framework_df, name):
    """
    从第一条encode开始
    """
    if name == 'Prefill':
        filter_name = 'encode'
    else:
        filter_name = 'batchFrameworkProcessing'
    first_batch_schedule_index = 0
    try:
        first_batch_schedule_index = framework_df[framework_df['name'] == filter_name].index[0]
    except IndexError:
        logger.warning(f"{name}: No data named {filter_name}")
    filter_df = framework_df.loc[first_batch_schedule_index:]
    return filter_df


def get_statistics_data(framework_df, filter_name):
    start_index = framework_df[framework_df['name'] == filter_name].index[-1]
    framework_df['max'] = framework_df.groupby('name')['during_time(microsecond)'].transform('max')
    framework_df['min'] = framework_df.groupby('name')['during_time(microsecond)'].transform('min')
    framework_df['mean'] = framework_df.groupby('name')['during_time(microsecond)'].transform('mean')
    framework_df['std'] = framework_df.groupby('name')['during_time(microsecond)'].transform('std')
    framework_df.insert(2, 'max', framework_df.pop('max'))
    framework_df.insert(3, 'min', framework_df.pop('min'))
    framework_df.insert(4, 'mean', framework_df.pop('mean'))
    framework_df.insert(5, 'std', framework_df.pop('std'))
    framework_df = framework_df.iloc[:, :10]
    return framework_df[start_index:]