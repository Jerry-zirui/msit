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

from msit_llm.common.log import logger
from msit_llm.logits_compare.utils import get_timestamp, l1_norm, execute_command
from components.utils.cmp_algorithm import cosine_similarity, kl_divergence
from msit_llm.common.utils import load_file_to_read_common_check, check_output_path_legality

CMP_LOGITS_ALG = {
    "cosine_similarity": cosine_similarity,
    "kl_divergence": kl_divergence,
}


class LogitsComparison:
    def __init__(self, gpu_logits_path, npu_logits_path, cosine_similarity, KL_divergence, L1_Norm, output, bad_case_path):
        self.gpu_logits_path = gpu_logits_path
        self.npu_logits_path = npu_logits_path
        self.cosine_similarity = cosine_similarity
        self.KL_divergence = KL_divergence
        self.L1_Norm = L1_Norm
        self.output = output
        self.bad_case_path = bad_case_path

    def run_compare_cmd(self):
        cmd_compare_logits = [
            "msit llm compare",
            "-gp {}".format(self.gpu_logits_path),
            "-mp {}".format(self.npu_logits_path),
            "-cl token",
            "-alg compare_alg.py:l1_norm"
            "-o {}".format(self.output)
        ]
        execute_command(cmd_compare_logits)
        logger.info("Compare command executed successfully.")

    def is_token_passed(self, cos_simi, KL, l1) -> str:
        if cos_simi > self.cosine_similarity and KL < self.KL_divergence and l1 < self.L1_Norm:
            return "TRUE"
        else:
            return "FALSE"

    def get_bad_case_compare_result():
        # todo： 利用bad case结果筛选logits比对的结果
        pass

    def logits_compare(self):
        if self.output is not None:
            self.output = check_output_path_legality(self.output)
        else:
            self.output = os.getcwd()
        
        self.run_compare_cmd()

        folders = [f for f in os.listdir(self.output) if os.path.isdir(os.path.join(self.output, f))]
        for folder in folders:
            if folder[0:16] != "msit_cmp_report_":
                folders.remove(folder)
        if len(folders) != 1:
            logger.error("Get compare result error: model dump layer error")
            raise RuntimeError
   
        msit_compare_result_csv = load_file_to_read_common_check(self.output + "/" + folders[0])
        cmp_res_csv = pd.read_csv(msit_compare_result_csv)
        cmp_res_csv['passed'] = None
        for index, row in cmp_res_csv:
            if self.KL_divergence is None:
                if row['golden_dtype'] != row['my_dtype']:
                    logger.info("Two type of data is not equal, KL_divergence default is 0.0001")
                    self.KL_divergence = 0.0001
                elif 'fp16' in row['golden_dtype']:
                    self.KL_divergence = 0.0001
                elif "bf16" in row['golden_dtype']:
                    self.KL_divergence = 0.005
            passed = self.is_token_passed(row['cosine_similarity'], row['kl_divergence'], row['l1_norm'])
            cmp_res_csv[index, 'passed'] = passed

        msit_compare_result_csv = check_output_path_legality(msit_compare_result_csv)
        cmp_res_csv.to_csv(msit_compare_result_csv, index=False)
        self.get_bad_case_compare_result()
