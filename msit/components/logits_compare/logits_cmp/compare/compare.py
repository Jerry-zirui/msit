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

import torch

class LogitsComparison:
    def __init__(self, gpu_logits_path, npu_logits_path, cosine_similarity, KL_divergence, L1_Norm):
        self.gpu_logits_path = gpu_logits_path
        self.npu_logits_path = npu_logits_path
        self.cosine_similarity = cosine_similarity
        self.KL_divergence = KL_divergence
        self.L1_Norm = L1_Norm
                
    def report(self, res):
        passed = "passed!" if res else "not passed!"
        print(f"The result of logits comparison is {passed}")
        print(f"KL_divergence: {self.KL_divergence}")
        print(f"cosine_similarity: {self.cosine_similarity}")
        print(f"L1_norm: {self.L1_Norm}")

    def logits_compare(self):
        
        kl_loss = torch.nn.KLDivLoss(log_target=True, reduction='sum')
        gpu_logits = gpu_logits.to(torch.float64)
        npu_logits = npu_logits.to(torch.float64)
        gpu_logsoftmax = torch.log_softmax(gpu_logits, dim=-1)
        npu_logsoftmax = torch.log_softmax(npu_logits, dim=-1)

        KL = kl_loss(npu_logsoftmax, gpu_logsoftmax)
        cos_simi = torch.cosine_similarity(gpu_logits, npu_logits)
        L1_norm = npu_logits.abs().sum()/gpu_logits.abs().sum() - 1

        res = ((KL >= self.KL_divergence) and (cos_simi >= self.cosine_similarity) and (L1_norm >= self.L1_Norm))

        self.report(res)
