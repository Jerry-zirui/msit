import numpy as np
import sqlite3
import pandas as pd
import msplot
import time
from preprocess import data_preparation
# from rank_analysis import RankAnalysis, consolidation_table

input_path = "/home/wgw/workspace/6k/pre_6k"  # profiling解析后数据
output_path = "/home/wgw/workspace/lq_ws/data2"  # 初步分析后数据json
data_preparation(input_path, output_path)

# 分析功能参数（穿刺demo，参数优化中
metric = "communication"  # 拓扑图热力图指标
is_all = True  # 是否展示所有rank
rank_id = 6  #选中rank 
top_num = 10
relation = "pp_group_ranks" 

# 读取解析json
msplot.data_parse(output_path)
# 画拓扑图
msplot.run_topo(metric, rank_id, is_all)
# 画卡之间的排序图
msplot.run_histogram(metric, relation, rank_id, is_all, top_num)


# 分析汇总COMUNICATION_OP数据
# com_op = consolidation_table(input_path)
# rank_analysis = RankAnalysis(com_op)
# dfs = consolidation_table(input_path)
# database = RankAnalysis(dfs)
# conn = sqlite3.connect('database-16.db') 
# database.dfs.to_sql('communication_op', conn, if_exists='replace')
# database.vote_df.to_sql('vote_result', conn, if_exists='replace')
# conn.close()


# 分析后的数据源，先使用vote.py生成一份db
conn = sqlite3.connect('/home/wgw/workspace/kbx/database-60k.db')
query_all = "SELECT * FROM communication_op WHERE across_nodes = 0"
com_op = pd.read_sql_query(query_all, conn)
query_vote = "SELECT * FROM vote_result"
comm_op_vote = pd.read_sql_query(query_vote, conn)
conn.close()
# 筛选transmit time
# print(com_op)
# filtered_com_op = com_op[(com_op['dataSize']==138412032) & (com_op['across_nodes']==0) & (com_op['related_ranks']==2)]
filtered_com_op = com_op[(com_op['across_nodes']==0)]

# print(filtered_com_op)

filtered_com_op = filtered_com_op.drop_duplicates(subset='opName')  # 消除op_name重复 

if len(filtered_com_op) > 20:
    filtered_com_op = filtered_com_op.sort_values(by="transmit_time")
    grouped = filtered_com_op.groupby(np.arange(len(filtered_com_op)) // (len(filtered_com_op) / 20))
    mean_values = grouped.first()
    last_com_op = mean_values.reset_index(drop=True)
    num = 20
else:
    last_com_op = filtered_com_op
    num = len(last_com_op)

# 打印总的communication time和transmit time
# print(f"total_communication:{rank_analysis.sum_all_communication}")
# print(f"total_transmit_time:{rank_analysis.sum_all_transmit_time}")
# 画投票结果
msplot.plot_histogram_vote(comm_op_vote, "rankId", "perpetrator_times", 16)
# 画筛选后的算子通信时间
msplot.plot_histogram_transmit(last_com_op, "opName", "transmit_time", num)

