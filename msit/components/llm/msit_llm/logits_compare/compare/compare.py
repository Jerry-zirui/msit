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

import torch
import pandas as pd

from compare_alg import l1_norm
from msit_llm.common.log import logger
from msit_llm.logits_compare.utils import get_timestamp
from msit_llm.logits_compare.utils import execute_command
from components.utils.cmp_algorithm import cosine_similarity, kl_divergence
from msit_llm.common.utils import load_file_to_read_common_check, check_output_path_legality

CMP_LOGITS_ALG = {
    "cosine_similarity": cosine_similarity,
    "kl_divergence": kl_divergence,
}


class LogitsComparison:
    def __init__(self, gpu_logits_path, npu_logits_path, cosine_similarity, KL_divergence, L1_Norm, output):
        self.gpu_logits_path = gpu_logits_path
        self.npu_logits_path = npu_logits_path
        self.cosine_similarity = cosine_similarity
        self.KL_divergence = KL_divergence
        self.L1_Norm = L1_Norm
        self.output = output

    # def run_compare_cmd(self):
    #     cmd_compare_logits = [
    #         "msit llm compare",
    #         "-gp {}".format(self.gpu_logits_path),
    #         "-mp {}".format(self.npu_logits_path),
    #         "-cl token",
    #         "-alg compare_alg.py:l1_norm"
    #         "-o {}".format(self.output)
    #     ]
    #     execute_command(cmd_compare_logits)

    def is_token_passed(self, cos_simi, KL, l1) -> str:
        if cos_simi > self.cosine_similarity and KL < self.KL_divergence and l1 < self.L1_Norm:
            return "TRUE"
        else:
            return "FALSE"

    def load_torch(self, logits_path) -> pd.DataFrame :
        logits_df = pd.DataFrame(columns=['index', 'logits', 'logits_flatten'])
        for request_name in os.listdir(logits_path):
            request_path = load_file_to_read_common_check(logits_path + '/' + request_name)
            for token_name in os.listdir(request_path):
                token_path = load_file_to_read_common_check(request_path + '/' + token_name)
                logits_data = torch.load(token_path).float()
                logits_data_flatten = logits_data.flatten()
                index = request_name + "_" + token_name
                logits_df = logits_df.append({'index': index, 'logits': logits_data, 'logits_flatten': logits_data_flatten},\
                                              ignore_index=True)

        return logits_df

    def logits_compare(self):
        if self.output is not None:
            self.output = check_output_path_legality(self.output)
        else:
            self.output = os.getcwd()
        
        # self.run_compare_cmd()

        # folders = [f for f in os.listdir(self.output) if os.path.isdir(os.path.join(self.output, f))]
        # for folder in folders:
        #     if folder[0:16] != "msit_cmp_report_":
        #         folders.remove(folder)
        # if len(folders) != 1:
        #     logger.error("Get compare result error: model dump layer error")
        #     raise RuntimeError

        gpu_logits_df = self.load_torch(self.gpu_logits_path)
        npu_logits_df = self.load_torch(self.npu_logits_path)

        logits_merged_df = gpu_logits_df.merge(npu_logits_df, on='index', how='left', suffixes=('_golden', '_test'), indicator=True)

        for index, row in logits_merged_df:
            cos_simi, _ = cosine_similarity(logits_merged_df['logits_flatten_golden'], logits_merged_df['logits_flatten_test'])
            kl_div, _ = kl_divergence(logits_merged_df['logits_flatten_golden'], logits_merged_df['logits_flatten_test'])
            L1_Norm, _ = l1_norm(logits_merged_df['logits_flatten_golden'], logits_merged_df['logits_flatten_test'])
            logits_merged_df[index, 'cosine_similarity'] = cos_simi
            logits_merged_df[index, 'kl_divergence'] = kl_div
            logits_merged_df[index, 'l1_norm'] = L1_Norm
            passed = self.is_token_passed(row['cosine_similarity'], row['kl_divergence'], row['l1_norm'])
            logits_merged_df[index, 'passed'] = passed

        compare_save_path = self.output + '/' + "logits_compare_result_" + get_timestamp() + ".csv"
        flags = os.O_WRONLY | os.O_CREAT
        modes = os.st.S_IRUSR | os.st.S_IWUSR | os.st.S_IRGRP
        with os.fdopen(os.open(compare_save_path, flags, modes), 'w') as file: 
            logits_merged_df.to_csv(file, encoding='utf-8', index=False)
   
        # msit_compare_result_csv = load_file_to_read_common_check(self.output + "/" + folders[0])
        # cmp_res_csv = pd.read_csv(msit_compare_result_csv)
        # cmp_res_csv['passed'] = None
        # for index, row in cmp_res_csv:
        #     if self.KL_divergence is None:
        #         if row['golden_dtype'] != row['my_dtype']:
        #             logger.info("Two type of data is not equal, KL_divergence default is 0.0001")
        #             self.KL_divergence = 0.0001
        #         elif 'fp16' in row['golden_dtype']:
        #             self.KL_divergence = 0.0001
        #         elif "bf16" in row['golden_dtype']:
        #             self.KL_divergence = 0.005
        #     passed = self.is_token_passed(row['cosine_similarity'], row['kl_divergence'], row['l1_norm'])
        #     cmp_res_csv[index, 'passed'] = passed

        # msit_compare_result_csv = check_output_path_legality(msit_compare_result_csv)
        # cmp_res_csv.to_csv(msit_compare_result_csv, index=False)
