import ast
import re

import ijson
import numpy as np
import pandas as pd


class ProfileParser:
    def __init__(self, file):
        self.file = file[0]
        self.batch = file[1]
        self.json = file[2]
        self.pre_process()
        self.split_performance_time()
        self.determine_stage()
        self.count_batch()

    def pd_split(self):
        decode_status = False
        prefill_status = False
        with open(self.json, 'r', encoding='utf-8') as f:
            for obj in ijson.items(f, 'item'):
                if not decode_status and "Decode" in obj.get("name", ""):
                    decode_status = True
                if not prefill_status and "Prefill" in obj.get("name", ""):
                    prefill_status = True
            if decode_status and not prefill_status:
                return "decode"
            elif prefill_status and not decode_status:
                return "prefill"
            else:
                return "both"

    def pre_process(self):
        self.file.rename(
            columns={
                'Op Name': 'Name',
                'OP Type': 'Type',
                'Task Type': 'Accelerator Core',
                'Task Start Time(us)': 'Start Time(us)',
                'Task Duration(us)': 'Duration(us)'
            },
            inplace=True
        )
        # 确保 Start Time(us) 列是数值类型
        self.file['Start Time(us)'] = pd.to_numeric(self.file['Start Time(us)'])
        self.file['Duration(us)'] = pd.to_numeric(self.file['Duration(us)'])
        self.file['time_diff'] = self.file['Start Time(us)'].shift(-1) - self.file['Start Time(us)'] - self.file[
            'Duration(us)']
        conditions = [
            self.file['Name'].str.contains(r"(?i).*(lcoc|lcom|lccl).*?[_0-9]", case=False, na=False),
            self.file['Name'].str.contains(r'matmul', case=False, na=False),
            self.file['Name'].str.contains(r'attention', case=False, na=False),
            self.file['Name'].str.contains(r'tensormove', case=False, na=False),
        ]

        choices = ['Communication', 'Matmul', "attention", "Memory"]

        self.file['Core Type'] = np.select(conditions, choices, default='Vector')
        if self.file["Type"].isna().any():
            self.file["Type"] = self.file["Name"].str.replace(r'[_0-9]+$', '', regex=True)

    def split_performance_time(self):
        self.file['Split'] = False
        mask = (self.file['Name'] == 'aclnnArgMax_CastAiCore_Cast') | (self.file['Name'] == 'aclnnTopk_CastAiCore_Cast')
        groups = (~mask).cumsum()
        mask_starts = self.file.index[mask]

        for start in mask_starts:
            subset = self.file.loc[start:]
            first_match = subset[(subset['time_diff'] > 800) | (subset['time_diff'].isna())].index.min()
            if first_match is not None:
                self.file.loc[first_match, 'Split'] = True

        self.file.at[self.file.index[-1], "Split"] = True

    def determine_stage(self):
        pd = self.pd_split()
        if pd != "both":
            self.file["Stage"] = pd
            print("pd分离")

        # 获取所有 Split=True 的行的索引
        split_indices = self.file[self.file['Split']].index.tolist()
        total_duration = self.file['Start Time(us)'].iloc[-1] - self.file['Start Time(us)'].iloc[0]
        start_row = 0

        for idx in split_indices:
            if pd == "both":
                has_prefill = self.file.loc[start_row:idx + 1, "Name"].str.contains(
                    r'(?i)flash.*attention', regex=True).any()
                has_decode = (self.file.loc[start_row:idx + 1, "Name"].str.contains(
                    r'(?i)paged.*attention', regex=True).any()
                              or self.file.loc[start_row:idx + 1, "Name"].str.contains("MLAKernel").any())

                if has_prefill and not has_decode:
                    self.file.loc[start_row:idx + 1, "Stage"] = "prefill"
                elif has_decode and not has_prefill:
                    self.file.loc[start_row:idx + 1, "Stage"] = "decode"
                else:
                    self.file.loc[start_row:idx + 1, "Stage"] = "other"

            time_diff = self.file.loc[idx, 'Start Time(us)'] + self.file.loc[idx, 'Duration(us)'] - self.file.loc[
                start_row, 'Start Time(us)']
            task_id_diff = self.file.loc[idx, 'Task ID'] - self.file.loc[start_row, 'Task ID']

            density = task_id_diff / time_diff if task_id_diff != 0 else float('inf')

            self.file.loc[start_row:idx + 1, 'density'] = density
            self.file.loc[idx, "Duration(ms)"] = time_diff / 1000
            self.file.loc[idx, "Start Time(ms)"] = str(round(self.file.loc[start_row, 'Start Time(us)'] / 1000))
            self.file.loc[idx, "Duration Ratio"] = f"{round(time_diff / total_duration * 100, 3)}%"
            start_row = idx + 1

        if (self.file["Stage"].eq("other")).all():
            density_mean = self.file["density"].mean()
            self.file.loc[self.file["density"] <= density_mean, "Stage"] = "prefill"
            self.file.loc[self.file["density"] > density_mean, "Stage"] = "decode"

        self.file['Stage_index'] = np.nan
        mask_decode = self.file['Split'] & (self.file["Stage"] == "decode")
        mask_prefill = self.file['Split'] & (self.file["Stage"] == "prefill")
        self.file.loc[mask_decode, 'Index'] = range(1, mask_decode.sum() + 1)
        mask_decode = self.file['Split'] | self.file["Stage"] == "decode"
        self.file.loc[mask_prefill, 'Index'] = range(1, mask_prefill.sum() + 1)
        self.file["Index"] = self.file["Index"].fillna(-1).astype(int)

    def count_batch(self):
        if self.batch is None:
            return
        # 初始化结果列
        self.batch['span_number'] = None

        current_span = None
        i = 0
        while i < len(self.batch):
            message = self.batch.at[i, 'message']

            # 匹配主模式: span=数字*{...dpBatch...
            match = re.match(r'^span=(\d+)\*\{', message)
            if match and 'dpBatch' in message:
                current_span = int(match.group(1))
                self.batch.at[i, 'span_number'] = current_span

                # 向下查找连续的同 span 行
                j = i + 1
                while j < len(self.batch):
                    next_message = self.batch.at[j, 'message']
                    if next_message.startswith(f'span={current_span}*'):
                        self.batch.at[j, 'span_number'] = current_span
                        j += 1
                    else:
                        break
                i = j  # 跳过已处理的连续行
            else:
                i += 1
                continue

        def process_group(group):
            # 去除每行 message 的 "span=数字*"
            cleaned = group['message'].str.replace(r'^span=\d+\*', '', regex=True)
            cleaned = cleaned.str.replace('^', '\"', regex=False)
            # 合并所有 message 内容为一个字符串
            messages = ''.join(cleaned)
            return messages

        # 按 span_number 分组聚合

        self.batch = self.batch.groupby('span_number', group_keys=False).apply(process_group)
        if not self.batch.empty:
            self.batch = self.batch.reset_index(name="message")
            self.batch["batch_size"] = self.batch["message"].apply(lambda x: len(ast.literal_eval(x)["rid"]))
        else:
            print("无batch信息")
            self.batch=None
