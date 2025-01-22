import csv
import re
import sys
from glob import glob

import numpy as np
import pandas as pd
import sqlite3
from multiprocessing import Pool, cpu_count
from tqdm import tqdm 



def process_element(element):
    parts = element.strip('"').split(';')
    
    # 获取最后一位
    try:
        n = int(parts[-1])  # 最后一位是 N
    except (ValueError, IndexError):
        return None  # 如果最后一位不是数字，返回 None
    
    # 动态计算预期长度
    expected_length = n + 7
    if len(parts) != expected_length:
        return None  # 如果长度不符合预期，返回 None
    
    dimensions = [tuple(map(int, part.split(','))) for part in parts if part]
    sum_dimensions = dimensions[:n]  # 前n个
    sum_val = sum(x[0] for x in sum_dimensions)  # 计算前n个的和
    return sum_val
                
def run(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('select name from sqlite_master where type="table"')
    table_names = cursor.fetchall()

    # 第一步：从 STRING_IDS 表格中获取 id 值
    op_picks = ['GroupedMatmul']
    placeholders = ', '.join(['?'] * len(op_picks))
    query = f"SELECT id FROM STRING_IDS WHERE value IN ({placeholders})"
    cursor.execute(query, op_picks)
    id_list = [ii[0] for ii in cursor.fetchall()]
    if id_list:
        # 动态生成占位符 (?, ?, ?, ...)
        placeholders = ', '.join(['?'] * len(id_list))
        query = f"""
        SELECT TASK.endNs - TASK.startNs AS total_duration
        FROM COMPUTE_TASK_INFO
        JOIN TASK ON COMPUTE_TASK_INFO.globalTaskId = TASK.globalTaskId
        WHERE COMPUTE_TASK_INFO.opType IN ({placeholders})
        """
        query2 = f"""
        SELECT STRING_IDS.value
        FROM COMPUTE_TASK_INFO
        JOIN STRING_IDS ON STRING_IDS.id = COMPUTE_TASK_INFO.inputShapes
        WHERE COMPUTE_TASK_INFO.opType IN ({placeholders})
        """
        cursor.execute(query, id_list)
        total_duration = cursor.fetchall()
        cursor.execute(query2, id_list)
        input_shapes = cursor.fetchall()
        total_duration_list = [item[0] for item in total_duration]
        input_shapes = [item[0] for item in input_shapes]
        input_shapes_result = []
        for element in input_shapes:
            input_shapes_result.append(process_element(element))
        filtered_input_shapes = pd.Series(input_shapes_result).dropna().sort_values()
        filtered_input_shapes = filtered_input_shapes.tolist()
    else:
        print("No matching ids found in STRING_IDS.")
        total_duration = 0
    # 关闭数据库连接
    conn.close()
    return total_duration_list, filtered_input_shapes

def process_file(file):
    # 提取 rank
    numbers = re.findall(r'\d+', file.split('/')[-1])
    rank = int(numbers[0] if numbers else 0)

    # 处理文件
    total_duration, input_shapes = run(file)
    input_shapes_str = ', '.join(map(str, input_shapes))

    # 返回结果
    return [
        str(rank),  # 将 rank 转换为字符串
        file,  # 文件名已经是字符串
        input_shapes_str,  # 将列表转换为字符串
        str(sum(input_shapes)),
        str(np.around(np.mean(total_duration))),  # 将平均值转换为字符串
        str(max(total_duration)),  # 将最大值转换为字符串
        str(sum(total_duration))
    ]

if __name__ == "__main__":

    collection_path = sys.argv[1]
    output_csv = 'fa_duration.csv'

    data = []
   
    # 遍历文件夹中的每个文件
    files = glob('{}/*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db'.format(collection_path), recursive=True)
    with Pool(processes=cpu_count()) as pool:
        data = list(tqdm(pool.imap(process_file, files), total=len(files), desc="Processing files"))
        

    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        # 写入CSV文件的标题行
        writer.writerow(['id', 'file_path', 'input shapes', 'sum input shapes','avg duration(ns)','max duration(ns)', 'sum duration(ns)'])
        writer.writerows(data)
    
    print(f"数据已保存到 {output_csv}")