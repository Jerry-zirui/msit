import pdb
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple, Union
from pathlib import Path
from multiprocessing import Pool
import concurrent.futures
import sqlite3
import pandas as pd
import numpy as np
import time
from tqdm import tqdm
from context import Context


QUERY_SQL = """
SELECT 
  rdm.rankid,
  si.value AS groupName,
  co.endNs - co.startNs AS communication_time,
  co.opType,
  et.name AS dataType,
  sii.value AS opName,
  host.hostUid As host_id,
  CASE
    WHEN et.name = 'INT8' THEN 1 * co.count 
    WHEN et.name = 'INT16' THEN 2 * co.count
    WHEN et.name = 'INT32' THEN 4 * co.count
    WHEN et.name = 'INT64' THEN 8 * co.count
    WHEN et.name = 'UINT64' THEN 8 * co.count 
    WHEN et.name = 'UINT8' THEN 1 * co.count
    WHEN et.name = 'UINT16' THEN 2 * co.count
    WHEN et.name = 'UINT32' THEN 4 * co.count
    WHEN et.name = 'FP16' THEN 2 * co.count
    WHEN et.name = 'FP32' THEN 4 * co.count
    WHEN et.name = 'FP64' THEN 8 * co.count 
    WHEN et.name = 'BFP16' THEN 2 * co.count
    WHEN et.name = 'INT128' THEN 16 * co.count 
  END AS dataSize

FROM 
  COMMUNICATION_OP co 
CROSS JOIN 
  RANK_DEVICE_MAP rdm 
JOIN 
  STRING_IDS si ON co.groupName = si.id
JOIN
  STRING_IDS sii ON co.opName = sii.id
JOIN 
  ENUM_HCCL_DATA_TYPE et ON co.dataType = et.id
JOIN
  HOST_INFO host
"""

@dataclass
class VoteCount:
    def __init__(self):
        self.perpetrator = 0
        self.victim = 0
        self.vote_count = 0

    def vote(self, transmit_time, communication_time, max_time):
        # print(transmit_time, communication_time, max_time)
        if transmit_time * 2 < communication_time:
            self.vote_victim()
        else:
            self.vote_perpetrator()
        self.count()

    def count(self):
        self.vote_count += 1

    def vote_victim(self):
        self.victim += 1

    def vote_perpetrator(self):
        self.perpetrator += 1

    def __str__(self):
        return f"vote_result: victim times: {self.victim}, perpetrator_times: {self.perpetrator}, vote times: {self.vote_count}"


class DataBase:
    def __init__(self, dfs):
        self.dfs = dfs
        self.vote_df = pd.DataFrame(columns=["rankId", "victim_times", "perpetrator_times", "count_times"])
        # vote result中根据rankId和groupName进行统计投票
        self.vote_result = defaultdict(lambda: defaultdict(VoteCount))
        self.sum_all_communication = 0
        self.sum_all_transmit_time = 0
        tt1 = time.time()
        self.add_transmit_time_to_table()
        tt2 = time.time()
        print(f"add to table:{tt2-tt1}")
        self.sum_vote_per_rank()
        tt3 = time.time()
        print(f"sum vote:{tt3-tt2}")
        self.sum_time_per_rank()
        tt4 = time.time()
        print(f"sum time:{tt4-tt3}")

    def add_transmit_time_to_table(self):
        group_dict = defaultdict(lambda: defaultdict(list))  # todo 可能用df更好？
        rankId_arr = self.dfs["rankId"].values
        groupName_arr = self.dfs["groupName"].values
        communication_time_arr = self.dfs["communication_time"].values
        opName_arr = self.dfs["opName"].values
        host_id_arr = self.dfs["host_id"].values
        transmit_time_arr = np.zeros((len(rankId_arr)), dtype=np.int64)
        related_ranks_arr = np.zeros((len(rankId_arr)), dtype=np.uint32)
        across_nodes_arr = np.zeros((len(rankId_arr)), dtype=np.bool_)

        # rankId, groupName, communication_time, opType, dataType, opName, dataSize
        #   0       1           2                   3       4         5         6
        for idx in range(len(rankId_arr)):
            group_dict[groupName_arr[idx]][opName_arr[idx]].append(idx)

        for group_name, ops_same_group in tqdm(group_dict.items(), desc="Processing DB data..."):
            for opName, ops in ops_same_group.items():
                # ops为同一次通信时，所有卡上采集的信息的list
                transmit_time = min([communication_time_arr[op_idx] for op_idx in ops])
                max_time = max([communication_time_arr[op_idx] for op_idx in ops])
                self.sum_all_communication += sum([communication_time_arr[op_idx] for op_idx in ops])
                self.sum_all_transmit_time += transmit_time * len(ops)

                for op_idx in ops:
                    if transmit_time * 2 > max_time:
                        self.vote_result[rankId_arr[op_idx]][groupName_arr[op_idx]].count()
                    else:
                        self.vote_result[rankId_arr[op_idx]][groupName_arr[op_idx]].vote(
                            transmit_time,
                            communication_time_arr[op_idx],
                            max_time
                        )
                # 根据host_id是否相同，判断这一次通信任务是否跨节点
                across_nodes_flag = len(set([host_id_arr[op_idx] for op_idx in ops])) != 1
                # 这一次通信
                related_ranks_num = len(ops)
                for op_idx in ops:
                    transmit_time_arr[op_idx] = transmit_time
                    related_ranks_arr[op_idx] = related_ranks_num
                    across_nodes_arr[op_idx] = across_nodes_flag

        self.dfs.insert(self.dfs.shape[1], 'transmit_time', transmit_time_arr)
        self.dfs.insert(self.dfs.shape[1], 'across_nodes', across_nodes_arr)
        self.dfs.insert(self.dfs.shape[1], 'related_ranks', related_ranks_arr)

    def sum_time_per_rank(self):
        tt1 = time.time()
        sum_per_rank = defaultdict(lambda: defaultdict(lambda: 0))
        communication_time_arr = self.dfs["communication_time"].values
        transmit_time_arr = self.dfs["transmit_time"].values
        rankId_arr = self.dfs["rankId"].values
        tt2 = time.time()
        print(f"time in sum per rank1: {tt2 - tt1}")

        for idx in range(len(rankId_arr)):
            sum_per_rank[rankId_arr[idx]]["communication_time"] += communication_time_arr[idx]
            sum_per_rank[rankId_arr[idx]]["transmit_time"] += transmit_time_arr[idx]
        tt3 = time.time()
        print(f"time in sum per rank2: {tt3 - tt2}")

        for key, value in sum_per_rank.items():
            sum_per_rank[key]["ratio"] = value["communication_time"] / value["transmit_time"]
        tt4 = time.time()
        print(f"time in sum per rank3: {tt4 - tt3}")
        self.vote_df["communication_time"] = 0
        self.vote_df["transmit_time"] = 0
        self.vote_df["ratio"] = 0
        for rankId, value in tqdm(sum_per_rank.items(), desc="summing total time..."):
            self.vote_df.loc[
                (self.vote_df["rankId"] == rankId), "communication_time"] = value["communication_time"]
            self.vote_df.loc[
                (self.vote_df["rankId"] == rankId), "transmit_time"] = value["transmit_time"]
            self.vote_df.loc[
                (self.vote_df["rankId"] == rankId), "ratio"] = value["ratio"]

    def sum_vote_per_rank(self):
        for rankId, items in tqdm(self.vote_result.items(), desc="summing vote result..."):
            victim = 0
            perpetrator = 0
            vote_count = 0
            for group_name, value in items.items():
                victim += value.victim
                perpetrator += value.perpetrator
                vote_count += value.vote_count
            self.vote_df.loc[len(self.vote_df.index)] = [rankId, victim, perpetrator, vote_count]
        self.vote_df = self.vote_df



DB_PATTERN = "ascend_pytorch_profiler_*.db"


# 定义一个函数，用于连接到SQL数据库并执行查询
def connect_and_process_sql(database_path: Path, query_sql: str) -> object:
    """
    连接到指定的SQL数据库路径，执行查询SQL，并返回查询结果。

    :param database_path: 数据库文件的路径
    :param query_sql: 要执行的SQL查询语句
    :return: 查询结果，通常是一个DataFrame对象
    """
    with sqlite3.connect(database_path) as conn:  # 使用with语句确保数据库连接正确关闭
        df = pd.read_sql_query(query_sql, conn)  # 使用pandas的read_sql_query方法执行SQL查询并返回DataFrame
    return df  # 返回查询结果DataFrame


def consolidation_table(input_path: Union[str, Path]) -> pd.DataFrame:
    """
    递归查找指定目录下所有匹配的数据库文件，并将每个数据库文件的查询结果合并到一个DataFrame中。

    :param input_path: 要搜索的目录路径或字符串形式的路径
    :return: 合并后的DataFrame对象，包含所有数据库文件的查询结果
    """
    path = Path(input_path)  # 将输入路径转换为Path对象
    all_json_objects = []  # 初始化一个空列表，用于存储所有JSON对象
    all_json_objects = pd.DataFrame(all_json_objects)  # 将空列表转换为DataFrame，用于后续合并

    # 递归查找所有匹配的数据库文件
    for db_file in tqdm(path.rglob(DB_PATTERN), desc="Loading DB data..."):
        if db_file.is_file():  # 确保是文件
            try:
                json_obj = connect_and_process_sql(db_file, QUERY_SQL)  # 调用函数执行查询并获取结果
                json_obj = pd.DataFrame(json_obj)  # 将查询结果转换为DataFrame
                all_json_objects = pd.concat([all_json_objects, json_obj], ignore_index=True)  # 合并DataFrame，忽略索引
            except:
                print(db_file)
                pass

    return all_json_objects  # 返回合并后的DataFrame

class DBLoader:
    def __init__(self, input_path):
        """
        递归查找指定目录下所有匹配的数据库文件，并将每个数据库文件的查询结果合并到一个DataFrame中。

        :param input_path: 要搜索的目录路径或字符串形式的路径
        :return: 合并后的DataFrame对象，包含所有数据库文件的查询结果
        """
        self.path = Path(input_path)  # 将输入路径转换为Path对象
        all_json_objects = []  # 初始化一个空列表，用于存储所有JSON对象
        self.all_json_objects = pd.DataFrame(all_json_objects)  # 将空列表转换为DataFrame，用于后续合并
        self.path_list = []
        for db_file in self.path.rglob(DB_PATTERN):
            if db_file.is_file():
                self.path_list.append(db_file)

    @staticmethod
    def _mapper_func(path_map):
        # json_obj = connect_and_process_sql(path_map, QUERY_SQL)  # 调用函数执行查询并获取结果
        # json_obj = pd.DataFrame(json_obj)  # 将查询结果转换为DataFrame

        # from multiprocessing import current_process
        # print(f"Process {current_process().name} handling {path_map}")

        try:
            json_obj = connect_and_process_sql(path_map, QUERY_SQL)  # 调用函数执行查询并获取结果
            json_obj = pd.DataFrame(json_obj)  # 将查询结果转换为DataFrame
        except:
            print('err mapper func')
            return None
        return json_obj

    def mapper_func(self, context):
        return context.map(
            self._mapper_func,
            self.path_list,
        )

    def concat_db(self, db_list):
        df_list = []
        for json_obj in db_list:
            if json_obj is not None:
                df_list.append(json_obj)
        self.all_json_objects = pd.concat(df_list, ignore_index=True)

    def run(self, context):
        tt1 = time.time()
        print("loading...")
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=128) as executor:
            mapper_res = self.mapper_func(context)
        # with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        #     # 提交任务到进程池并获取结果
        #     mapper_res = list(executor.map(self._mapper_func, self.path_list))
        tt2 = time.time()
        print(f"loading time: {tt2 - tt1}")
        print("concating...")
        self.concat_db(mapper_res)



# FOLDER_PATH = "D:/网络工具/tp-pp/"
FOLDER_PATH = "/home/wgw/workspace/kbx/lite_result"
# FOLDER_PATH = "/home/wgw/workspace/6k/pre_6k"


t1 = time.time()
data_loader = DBLoader(FOLDER_PATH)
with Context.create_context("concurrent") as context:
    data_loader.run(context)
# data_loader.run()

t2 = time.time()
print(f"data loader cost time:{t2 - t1}")
dfs = data_loader.all_json_objects




# t1 = time.time()
# dfs = consolidation_table(FOLDER_PATH)
# t2 = time.time()
# print(f"loading cost time:{t2 - t1}")


database = DataBase(dfs)
t3 = time.time()
print(f"processing cost time:{t3 - t2}")



conn = sqlite3.connect('database-16.db') 
# conn = sqlite3.connect('database-16.db') 
database.dfs.to_sql('communication_op', conn, if_exists='replace')
database.vote_df.to_sql('vote_result', conn, if_exists='replace')
conn.close()