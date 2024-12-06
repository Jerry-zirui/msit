#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.
import os
import ast
import json
from typing import List, Tuple, Union
from pathlib import Path

import sqlite3
import pandas as pd

# DB_PATTERN = "ascend_pytorch_profiler_*.db"
# 定义数据库文件匹配模式，这里匹配名为"cluster_analysis.db"的数据库文件
DB_PATTERN = "cluster_analysis.db"

# 定义元数据文件匹配模式，这里匹配名为"profiler_metadata.json"的元数据文件
META_PATTERN = "profiler_metadata.json"

# QUERY_SQL = """select
#     datetime(a.startNs / 1000000000, 'unixepoch') || '.' || printf('%09d', a.startNs % 1000000000) AS formatted_start_ns
#     ,datetime(a.endNs / 1000000000, 'unixepoch') || '.' || printf('%09d', a.endNs % 1000000000) AS formatted_end_ns
#     ,*
# from (TASK a left join COMMUNICATION_TASK_INFO b on a.globalTaskId=b.globalTaskId) c left join COMMUNICATION_OP d on c.opId=d.opId
# """

# 定义SQL查询语句，用于从数据库中选择特定的任务信息
# 这个查询语句选择了任务的开始和结束时间（格式化为可读的日期时间格式）、
# 以及任务的详细信息，并将任务信息与通信任务信息进行左连接查询。
# 由于您提供了一个新的QUERY_SQL，我将使用您提供的新的查询语句。
QUERY_SQL = """
select
    [index] as rank,
    computing,
    communication,
    communication_not_overlapped,
    free
from ClusterStepTraceTime 
where 
    [type]='rank' and
    step='1'
"""


def resolve_database_paths(path: Path) -> Tuple[List[Path], List[Path]]:
    """
    在指定路径下递归查找数据库文件和元数据文件。
    :param path: 要搜索的目录路径。
    :return: 包含数据库文件路径和元数据文件路径的两个列表。
    """
    db_files, meta_files = [], []
    for sub_path in path.rglob(pattern=DB_PATTERN):  # 递归搜索数据库文件
        if sub_path.is_file():  # 确保是文件
            db_files.append(sub_path)
    for sub_path in path.rglob(pattern=META_PATTERN):  # 递归搜索元数据文件
        if sub_path.is_file():
            meta_files.append(sub_path)
    return db_files, meta_files

def connect_and_process(database_path: Path, query_sql: str) -> object:
    """
    连接数据库并执行SQL查询，然后处理查询结果。
    :param database_path: 数据库文件的路径。
    :param query_sql: 要执行的SQL查询语句。
    :return: 处理后的查询结果。
    """
    with sqlite3.connect(database_path) as conn:  # 连接数据库
        df = pd.read_sql_query(query_sql, conn)  # 执行查询并将结果加载到DataFrame
    return dataframe_process(df)  # 处理DataFrame

def dataframe_process(df: pd.DataFrame) -> object:
    """
    处理DataFrame，将其转换为字典。
    :param df: 要处理的DataFrame。
    :return: 转换后的字典。
    """
    df.set_index('rank', inplace=True)  # 将'rank'列设置为索引
    return df.to_dict(orient="index")  # 将DataFrame转换为字典

def process_meta_file(meta_path_list: List[Path]) -> dict:
    """
    处理元数据文件，提取通信组信息。
    :param meta_path_list: 元数据文件路径列表。
    :return: 包含通信组信息的字典。
    """
    def list_str_to_list(list_str: str) -> List[str]:
        """
        将字符串表示的列表转换为实际的列表。
        :param list_str: 字符串表示的列表。
        :return: 转换后的列表。
        """
        int_list = ast.literal_eval(list_str)  # 将字符串转换为列表
        str_list = list(map(str, int_list))  # 将列表中的整数转换为字符串
        return str_list

    communication_group = {}  # 初始化通信组字典
    for file_path in meta_path_list:  # 遍历元数据文件
        with open(file_path, mode="r") as f:  # 打开文件
            meta_dict = json.load(f)  # 加载JSON数据
        global_rank = meta_dict["global_rank"]  # 获取全局排名
        ranks_in_pp_group = list_str_to_list(meta_dict["ranks_in_pp_group"])  # 处理PP组排名
        ranks_in_tp_group = list_str_to_list(meta_dict["ranks_in_tp_group"])  # 处理TP组排名
        communication_group[global_rank] = {"pp_group_ranks": ranks_in_pp_group, "tp_group_ranks": ranks_in_tp_group}  # 存储通信组信息
    return communication_group

def data_preparation(input_path: Union[str, Path], output_path: Union[str, Path]):
    """
    准备数据，输出通信域的拓扑文件和相关时间指标的文件。
    :param input_path: profiling文件所在路径。
    :param output_path: 输出文件路径。
    :return: 无返回值。
    """
    path = Path(input_path)  # 转换输入路径为Path对象
    dbs, metas = resolve_database_paths(path)  # 解析数据库和元数据文件路径

    comm_group = process_meta_file(metas)  # 处理元数据文件
    comm_group_file = os.path.join(output_path, "comm_group.json")  # 构造通信组文件路径
    with open(comm_group_file, mode="w") as f:  # 打开文件
        json.dump(comm_group, f)  # 写入通信组信息

    json_obj = connect_and_process(dbs[0], QUERY_SQL)  # 连接数据库并处理数据
    output_file = os.path.join(output_path, "output_data.json")  # 构造输出文件路径
    with open(output_file, mode="w") as f:  # 打开文件
        json.dump(json_obj, f)  # 写入处理后的数据
