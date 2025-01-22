#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.
import os
import re
import ast
import json
from typing import List, Tuple, Union
from pathlib import Path
from collections import defaultdict
import sqlite3
import pandas as pd
import pdb


DB_PATTERN = "ascend_pytorch_profiler_*.db"
CLUSTER_DB_PATTERN = "cluster_analysis.db"
META_PATTERN = "profiler_metadata.json"


# CLUSTER_QUERY_SQL = """select
#     datetime(a.startNs / 1000000000, 'unixepoch') || '.' || printf('%09d', a.startNs % 1000000000) AS formatted_start_ns
#     ,datetime(a.endNs / 1000000000, 'unixepoch') || '.' || printf('%09d', a.endNs % 1000000000) AS formatted_end_ns
#     ,*
# from (TASK a left join COMMUNICATION_TASK_INFO b on a.globalTaskId=b.globalTaskId) c left join COMMUNICATION_OP d on c.opId=d.opId
# """


QUERY_SQL = """
select 
    b.value 
from MSTX_EVENTS a left join STRING_IDS b on a.message=b.id
where
    a.category!=0
"""


CLUSTER_QUERY_SQL = """
select
    [index] as rank,
    computing,
    communication,
    communication_not_overlapped,
    free
from ClusterStepTraceTime 
where 
    [type]='rank'
"""


def resolve_database_paths(path: Path) -> Tuple[List[Path], List[Path]]:
    # db_files, meta_files = [], []
    cluster_dbs, dbs = [], []
    for sub_path in path.rglob(pattern=CLUSTER_DB_PATTERN):
        if sub_path.is_file():
            cluster_dbs.append(sub_path)
    for sub_path in path.rglob(pattern=DB_PATTERN):
        if sub_path.is_file():
            dbs.append(sub_path)
    # for sub_path in path.rglob(pattern=META_PATTERN):
    #     if sub_path.is_file():
    #         meta_files.append(sub_path)
    return cluster_dbs, dbs


def connect_and_process(database_path: Path, query_sql: str, flag=True) -> pd.DataFrame:
    with sqlite3.connect(database_path) as conn:
        df = pd.read_sql_query(query_sql, conn)
        # if flag == False:
        #     pdb.set_trace()
    return df


def dataframe_process(df: pd.DataFrame) -> object:
    df.set_index('rank', inplace=True)
    res = df.to_dict(orient="index")
    
    return res


def process_meta_file(meta_path_list: List[Path]) -> dict:
    def list_str_to_list(list_str: str) -> List[str]:
        int_list = ast.literal_eval(list_str)
        str_list = list(map(str, int_list))
        return str_list
    communication_group = {}
    for file_path in meta_path_list:
        with open(file_path, mode="r") as f:
            meta_dict = json.load(f)
        global_rank = meta_dict["global_rank"]
        ranks_in_pp_group = list_str_to_list(meta_dict["ranks_in_pp_group"])
        ranks_in_tp_group = list_str_to_list(meta_dict["ranks_in_tp_group"])
        communication_group[global_rank] = {"pp_group_ranks": ranks_in_pp_group, "tp_group_ranks": ranks_in_tp_group}
    return communication_group


def parse_mstx_events(dfs):
    def df_contains(df, pattern):
        return df[df['value'].str.contains(pattern, regex=True, na=False)]['value']

    comm_group = defaultdict(dict)
    ranks_in_group = defaultdict(list)
    for df in dfs:
        
        group_value = df_contains(df, 'communication_group_name_map: {')
        pp_group_name = re.search(r"communication_group_name_map: {'pp': '(.+)'}", group_value.iloc[0]).group(1)
        tp_group_name = re.search(r"communication_group_name_map: {'tp': '(.+)'}", group_value.iloc[1]).group(1)
        ep_group_name = re.search(r"communication_group_name_map: {'ep': '(.+)'}", group_value.iloc[2]).group(1)
        dp_group_name = re.search(r"communication_group_name_map: {'dp': '(.+)'}", group_value.iloc[3]).group(1)

        rank_values = df_contains(df, 'communication_rank_map: {') # todo 1203在客户那边采集的数据用这行

        # rank_values = df_contains(df, 'communication_group_rank_map: {') # todo 实际应该用这个，蚂蚁那边采的代码有问题，描述字段不对
        

        global_ranks = -1 
        for rank_value in rank_values.iloc:
            # group_name = re.search(r"communication_group_rank_map: {'(.+)': '{(\d+): (\d+)}'}", rank_value).group(1)
            # rank_id = re.search(r"communication_group_rank_map: {'(.+)': '{(\d+): (\d+)}'}", rank_value).group(3)

            group_name = re.search(r"communication_rank_map: {'(.+)': '{(\d+): (\d+)}'}", rank_value).group(1)  # 同上
            rank_id = re.search(r"communication_rank_map: {'(.+)': '{(\d+): (\d+)}'}", rank_value).group(3)
            if global_ranks == -1:
                global_ranks = rank_id
            else:
                assert rank_id == global_ranks, "global rank doesn't match!"
        
        comm_group[global_ranks]['pp'] = pp_group_name
        comm_group[global_ranks]['tp'] = tp_group_name
        comm_group[global_ranks]['ep'] = ep_group_name
        comm_group[global_ranks]['dp'] = dp_group_name

        ranks_in_group[pp_group_name].append(global_ranks)
        ranks_in_group[tp_group_name].append(global_ranks)
        ranks_in_group[ep_group_name].append(global_ranks)
        ranks_in_group[dp_group_name].append(global_ranks)
        
    communication_group = defaultdict(dict)
    for rank_id in comm_group:
        communication_group[rank_id]["pp_group_ranks"] = ranks_in_group[comm_group[rank_id]["pp"]]
        communication_group[rank_id]["tp_group_ranks"] = ranks_in_group[comm_group[rank_id]["tp"]]
        communication_group[rank_id]["ep_group_ranks"] = ranks_in_group[comm_group[rank_id]["ep"]]
        communication_group[rank_id]["dp_group_ranks"] = ranks_in_group[comm_group[rank_id]["dp"]]
    return communication_group


def data_preparation(input_path: Union[str, Path], output_path: Union[str, Path]):
    """
    根据profiling文件的路径，输出通信域的拓扑文件`comm_group.json`，以及相关时间指标的文件`output_data.json`
    :param input_path: profiling文件所在路径
    :param output_path: 输出的的文件路径
    :return:
    """
    path = Path(input_path)
    cluster_dbs, dbs = resolve_database_paths(path)
    # comm_group = process_meta_file(metas)
    dfs = [connect_and_process(db, QUERY_SQL) for db in dbs]

    comm_group = parse_mstx_events(dfs)
    comm_group_file = os.path.join(output_path, "comm_group.json")
    with open(comm_group_file, mode="w") as f:
        json.dump(comm_group, f, indent=4)
    
    df = connect_and_process(cluster_dbs[0], CLUSTER_QUERY_SQL, flag=False)
    json_obj = dataframe_process(df)
    
    output_file = os.path.join(output_path, "output_data.json")
    with open(output_file, mode="w") as f:
        json.dump(json_obj, f, indent=4)


