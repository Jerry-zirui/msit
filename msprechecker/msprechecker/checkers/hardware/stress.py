# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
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

from statistics import mean

from ..base import BaseChecker
from ...collectors import CPUStressCollector, NPUStressCollector
from ...utils import CheckErrorContainer


class StressChecker(BaseChecker):
    def __init__(self, threshold=0.2):
        super().__init__()
        self.threshold = threshold

    @staticmethod
    def _check(collector, threshold):
        errors = []
        collected_data = collector.collect()

        if collector.errors or not collected_data:
            return collector.errors

        mean_time_cost = mean(collected_data)
        if mean_time_cost == 0:
            mean_time_cost += 1e-6 # this should not happen since there will be no negative time cost

        expected_time_cost = threshold * mean_time_cost + mean_time_cost
        for i, time_cost in enumerate(collected_data):
            score = (time_cost - mean_time_cost) / mean_time_cost
            if score > threshold:
                errors.append(CheckErrorContainer(
                    path=f"Core ID: {i}",
                    actual=f"Time Cost: {time_cost:.3f}ms",
                    expected=f"Time Cost <= {expected_time_cost:.3f}ms",
                    reason=f"该核计算时长大于平均时长的 {score:.2%}",
                    severity="high" 
                ))

        return errors
    
    def check(self):
        return {
            'cpu': self._check(CPUStressCollector(), self.threshold),
            'npu': self._check(NPUStressCollector(), self.threshold)
        }
