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

from .base import BaseStressCollector
from ...utils import SimpleProgressBar


class NPUStressCollector(BaseStressCollector):
    def __init__(self):
        super().__init__()
        try:
            import torch_npu
        except ImportError as e:
            error_context = self.create_error_context(__file__, '__init__', 22)
            self.add_error(
                error_context,
                "当前环境没有安装 torch_npu",
                str(e)
            )
            self.torch_npu = None
        else:
            self.torch_npu = torch_npu

    def collect(self):
        if not self.torch_npu:
            return []

        device_ids = self.torch_npu.npu.device_count()
        output = [0 for _ in range(device_ids)]

        for device_id in SimpleProgressBar(range(device_ids)):
            # 创建事件对象，用于记录运算的开始和结束时间
            start_event = self.torch_npu.npu.Event(enable_timing=True)
            end_event = self.torch_npu.npu.Event(enable_timing=True)

            start_event.record()
            self._matmul_stress_test('npu', device_id)
            end_event.record()

            # 同步当前流，确保全部运算均已完成
            self.torch_npu.npu.current_stream().synchronize()
            npu_time = start_event.elapsed_time(end_event)
            output[device_id] = npu_time

        return output

#     def do_precheck(self, envs: str, **kwargs):
#         if not envs:
#             logger.warning("No NPUs available for hardware checking")
#             return

#         time_all = envs
        
#         npu_analyze = TimeAnalyze(time_all)
#         slow_rank, slow_time, max_ratio, is_problem = npu_analyze.time_analyze()

#         if is_problem:
#             action = f"检查npu {slow_rank} 状态"
#             reason = f"npu计算时长 {slow_time}ms 大于平均时长的 {round(max_ratio * 100)}%"
#             show_check_result("hardware", "npu_checker", CheckResult.ERROR, action=action, reason=reason)
#         else:
#             show_check_result("hardware", "npu_checker", CheckResult.OK)


# npu_checker = NPUChecker()
