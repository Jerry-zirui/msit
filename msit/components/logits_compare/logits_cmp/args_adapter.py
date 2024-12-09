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

class LogitsComparisonArgsAdapter():
    def __init__(self, run_mode, gpu_result_path, npu_result_path, environment,
                 dataset, gpu_run_script, npu_run_script, output, token_length, 
                 bad_case_list, gpu_logits_path, npu_logits_path, cosine_similarity, 
                 KL_divergence, L1_Norm):
        self.run_mode = run_mode
        self.gpu_result_path = gpu_result_path
        self.npu_result_path = npu_result_path
        self.environment = environment
        self.gpu_run_script = gpu_run_script
        self.npu_run_script = npu_run_script
        self.dataset = dataset
        self.output = output
        self.token_length = token_length
        self.bad_case_list = bad_case_list
        self.gpu_logits_path = gpu_logits_path
        self.npu_logits_path = npu_logits_path
        self.cosine_similarity = cosine_similarity
        self.KL_divergence = KL_divergence
        self.L1_Norm = L1_Norm

    def get_all_args_dict(self):
        args_dict = {}
        args_dict.update({'--run_mode':self.run_mode})
        args_dict.update({'--gpu_result_path':self.gpu_result_path})
        args_dict.update({'--npu_result_path':self.npu_result_path})
        args_dict.update({'--environment':self.environment})
        args_dict.update({'--gpu_run_script':self.gpu_run_script})
        args_dict.update({'--npu_run_script':self.npu_run_script})
        args_dict.update({'--dataset':self.dataset})
        args_dict.update({'--output':self.output})
        args_dict.update({'--token_length':self.token_length})
        args_dict.update({'--bad_case_list':self.bad_case_list})
        args_dict.update({'--gpu_logits_path':self.gpu_logits_path})
        args_dict.update({'--npu_logits_path':self.npu_logits_path})
        args_dict.update({'--cosine_similarity':self.cosine_similarity})
        args_dict.update({'--KL_divergence':self.KL_divergence})
        args_dict.update({'--L1_Norm':self.L1_Norm})
        return args_dict