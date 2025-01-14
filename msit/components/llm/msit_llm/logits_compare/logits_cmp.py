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


from msit_llm.logits_compare.dump.logits_dump import LogitsDump
from msit_llm.logits_compare.compare.compare import LogitsComparison


def logits_evaluation(args):
    if (args.run_mode == "dump"):
        logits_dump = LogitsDump(args.bad_case_path, args.model_infer_cmd, args.max_layer_id, args.dataset_type, args.dataset_path,
                                     args.token_length, args.gpu_acc_path, args.npu_acc_path, args.output)
        logits_dump.dump_logits()
    elif (args.run_mode == "compare"):
        logits_comparison = LogitsComparison(args.gpu_logits_path, args.npu_logits_path, args.cosine_similarity,
                                             args.KL_divergence, args.L1_Norm, args.output, args.bad_case_path)
        logits_comparison.logits_compare()
