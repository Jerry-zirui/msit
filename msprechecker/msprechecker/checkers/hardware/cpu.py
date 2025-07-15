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

from ...utils import ErrorContainer


class BaseStressChecker:
    def __init__(self, collector, threshold=0.2):
        self.threshold = threshold
        self.collector = collector

    def check(self):
        errors = []
        collected_data = self.collector.collect()
        if not collected_data:
            return errors

        mean_time_cost = mean(collected_data)
        if mean_time_cost == 0:
            mean_time_cost += 1e-6 # this should not happen since there will be no negative time cost

        for i, time_cost in enumerate(collected_data):
            score = (time_cost - mean_time_cost) / mean_time_cost
            if score > self.threshold:
                errors.append(ErrorContainer(
                    path=f"cpu.{i}",
                    actual=f"time: {time_cost}, score: {score}",
                    expected=f"score <= {self.threshold}",
                    reason="No Reason",
                    severity="high"
                ))
            
        return errors
