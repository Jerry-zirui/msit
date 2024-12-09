# Copyright (c) 2024-2024 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
from msit.components.logits_compare.utils.utils import get_args, check_int_args_max_limit
from args_adapter import LogitsComparisonArgsAdapter
from logits_cmp import logits_evaluation

if __name__ == "__main__":
    args = get_args()
    check_int_args_max_limit(args)

    args = LogitsComparisonArgsAdapter(args.run_mode, args.gpu_result_path, args.npu_result_path, args.dataset,
                                       args.gpu_run_script, args.npu_run_script, args.output, args.token_length,
                                       args.bad_case_list, args.gpu_logits_path, args.npu_logits_path,
                                       args.cosine_similarity, args.KL_divergence, args.L1_Norm)
    ret = logits_evaluation(args)
    exit(ret)

# gpu_result_path, npu_result_path, dataset, output, bad_case_list, token_length, gpu_logits, npu_logits
# 