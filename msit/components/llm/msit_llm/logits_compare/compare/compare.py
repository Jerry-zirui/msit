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

from utils.log import logger
from msit.components.utils.cmp_algorithm import cosine_similarity, kl_divergence, l1_norm
from msit.components.llm.msit_llm.compare.cmp_utils import BasicDataInfo, fill_row_data, check_tensor,\
                                                            save_compare_reault_to_csv

CMP_LOGITS_ALG = {
    "cosine_similarity": cosine_similarity,
    "kl_divergence": kl_divergence,
    "L1_Norm": l1_norm
}

class LogitsComparison:
    def __init__(self, gpu_logits_path, npu_logits_path, cosine_similarity, KL_divergence, L1_Norm, output):
        self.gpu_logits_path = gpu_logits_path
        self.npu_logits_path = npu_logits_path
        self.cosine_similarity = cosine_similarity
        self.KL_divergence = KL_divergence
        self.L1_Norm = L1_Norm
        self.output = output
                
    def report(self, res):
        passed = "passed!" if res else "not passed!"
        print(f"The result of logits comparison is {passed}")
        print(f"KL_divergence: {self.KL_divergence}")
        print(f"cosine_similarity: {self.cosine_similarity}")
        print(f"L1_norm: {self.L1_Norm}")

    def compare_token_logits(self, gpu_logits, npu_logits):
        row_data, fail_messages = {}, []
        tensor_pass, message = check_tensor(gpu_logits, npu_logits)
        if not tensor_pass:
            logger.debug(f"check tensor failed: {message}")
            row_data['cmp_fail_reason'] = message
            return row_data
        
        for alg_name, cmp_alg in list(CMP_LOGITS_ALG.items()):
            cmp_result, message = cmp_alg(gpu_logits, npu_logits)
            row_data[alg_name] = cmp_result
            if len(message) > 0:
                fail_messages.append(message)
        row_data['cmp_fail_reason'] = " ".join(fail_messages)
        
        if row_data['cosine_similarity'] > self.cosine_similarity and row_data['kl_divergence'] < self.KL_divergence \
            and row_data['L1_Norm'] < self.L1_Norm:
            row_data['passed'] = "TRUE"
        else:
            row_data['passed'] = "FALSE"

        return row_data

    def load_logits(logits_path):
        pass

    def logits_compare(self):
        if self.output is not None:
            check_output_path(self.output)
        else:
            self.output = os.getcwd()
        gpu_logits_list = self.load_logits(self.gpu_logits_path)
        npu_logtis_list = self.load_logits(self.npu_logits_path)
        gathered_row_data = []
        for gpu_logits, npu_logtis in zip(gpu_logits_list, npu_logtis_list):
            row_data = self.compare_token_logits(gpu_logits, npu_logtis)
            gathered_row_data.append(row_data)
        return save_compare_reault_to_csv(gathered_row_data, self.output)

