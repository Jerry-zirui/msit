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


from args_adapter import LogitsComparisonArgsAdapter
from bad_case.bad_case_analyze import Analyzer
from dump.logits_dump import LogitsDump
from compare.compare import LogitsComparison
from utils.utils import check_valid_args


def logits_evaluation(args:LogitsComparisonArgsAdapter):
    if (args.run_mode == "dump"):
        if (args.bad_case_list != None):
            logits_dump = LogitsDump(args.bad_case_list, args.gpu_run_script, args.npu_run_script,
                                     args.token_length, args.environment)
            logits_dump.dump_logits()
        else:
            check_valid_args()
            bad_case_list = Analyzer.from_csv(args.gpu_result_path, args.npu_result_path)
            logits_dump = LogitsDump(bad_case_list, args.gpu_run_script, args.npu_run_script,
                                     args.token_length, args.environment)
            logits_dump.dump_logits()
    elif (args.run_mode == "compare"):
        check_valid_args()
        logits_comparison = LogitsComparison(args.gpu_logits_path, args.npu_logits_path, args.cosine_similarity,
                                             args.KL_divergence, args.L1_Norm)
        logits_comparison.logits_compare()
