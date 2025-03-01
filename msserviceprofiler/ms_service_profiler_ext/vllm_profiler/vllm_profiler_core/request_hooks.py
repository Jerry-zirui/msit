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
import time

from vllm.sequence import SequenceGroupMetadata
from ms_service_profiler import Profiler, Level
from .vllm_hooker_base import vLLMHookerBase
from .profiling_csv_writer import profiling_csv_writer as pp


# generate -> add_request -> schedule -> execute_model
# 在请求进入引擎时记录时间戳，用于后续计算队列等待时间。
class EngineRequestTrackerHook(vLLMHookerBase):
    vllm_version = ("0.6.3", "0.6.3")

    def init(self):
        from vllm.engine.llm_engine import LLMEngine
        from vllm.engine.async_llm_engine import AsyncLLMEngine

        def add_request_maker(ori_func):
            def add_request(this, request_id, prompt, *args, **kwargs):
                # 记录请求进入系统的时间
                pp.put_event({
                    'event_type': 'request_added',
                    'request_id': request_id,
                    'timestamp': time.time(),
                    'data': {
                        # 'prompt': prompt,
                        # 'input_tokens': len(prompt.token_ids) if hasattr(prompt, 'token_ids') else 0
                    }
                })
                return ori_func(this, request_id, prompt, *args, **kwargs)
            return add_request

        self.do_hook([LLMEngine.add_request, AsyncLLMEngine.add_request], add_request_maker)


# 通过调度器获取 prefill/decode 阶段的请求元数据
class SchedulerHook(vLLMHookerBase):
    vllm_version = ("0.6.3", "0.6.3")

    def init(self):
        from vllm.engine.llm_engine import LLMEngine
        from vllm.core.scheduler import Scheduler

        def schedule_maker(ori_func):
            def schedule(this, *args, **kwargs):
                # 调用原始调度方法
                result = ori_func(this, *args, **kwargs)
                print(f">>>> schedule, {result[0][0].seq_data = }, {result[0][0].is_prompt}")
                # >>>> schedule, result[0][0].seq_data = {0: SequenceData(prompt_token_ids=array('l', [128000, 791, 6864, 315, 9822, 374]),
                # output_token_ids=(), cumulative_logprob=0.0, get_num_computed_tokens=0},
                # True

                # 提取 prefill/decode 请求
                for seq_group in result[0]:
                    request_id = seq_group.request_id
                    input_token_ids = seq_group.seq_data
                    input_tokens = len(input_token_ids)

                    # 判断阶段 (prefill or decode)
                    if seq_group.is_prompt:
                        pp.put_event({
                            'event_type': 'prefill_start',
                            'request_id': request_id,
                            'timestamp': time.time(),
                            'data': {
                                'input_tokens': input_tokens
                            }
                        })
                    else:
                        pp.put_event({
                            'event_type': 'decode_start',
                            'request_id': request_id,
                            'timestamp': time.time(),
                            'data': {}
                        })

                return result
            return schedule

        # Hook 调度器的 schedule 方法
        self.do_hook([Scheduler.schedule], schedule_maker)


# 通过 Worker 的执行方法捕获实际推理耗时
class WorkerExecuteHook(vLLMHookerBase):
    vllm_version = ("0.6.3", "0.6.3")

    def init(self):
        from vllm.worker.worker import Worker

        def execute_model_maker(ori_func):
            def execute_model(this, execute_model_req, *args, **kwargs):
                print(f">>>> execute_model")
                start_time = time.time()
                # 判断阶段
                seq_group_metadata_list = execute_model_req.seq_group_metadata_list
                is_prefill = any(meta.is_prompt for meta in seq_group_metadata_list)

                # 执行原始方法
                output = ori_func(this, execute_model_req, *args, **kwargs)

                duration = time.time() - start_time

                # 记录事件
                for meta in seq_group_metadata_list:
                    request_id = meta.request_id
                    event_type = 'prefill_end' if is_prefill else 'decode_end'
                    pp.put_event({
                        'event_type': event_type,
                        'request_id': request_id,
                        'timestamp': time.time(),
                        'data': {
                            'duration': duration,
                            'output_tokens': 1 if not is_prefill else 0  # decode 阶段每次生成 1 token
                        }
                    })

                return output
            return execute_model

        self.do_hook([Worker.execute_model], execute_model_maker)


# 捕获请求完成或失败事件
class ServerGenerateHook(vLLMHookerBase):
    vllm_version = ("0.6.3", "0.6.3")

    def init(self):
        from vllm.engine.async_llm_engine import AsyncLLMEngine
        from vllm.utils import iterate_with_cancellation

        cache_gen_2_req_id = {}  # Recording request_id in `generate`, and save in `iterate_with_cancellation_maker`

        def engine_generate_maker(ori_func):
            def generate(this, prompt, sampling_params, request_id, *args, **kwargs):
                print(f">>>> generate")
                try:
                    # 记录请求开始处理时间
                    pp.put_event({
                        'event_type': 'processing_start',
                        'request_id': request_id,
                        'timestamp': time.time(),
                        'data': {}
                    })
                    ret = ori_func(this, prompt, sampling_params, request_id, *args, **kwargs)
                    cache_gen_2_req_id[id(ret)] = request_id
                    return ret
                except Exception as e:
                    pp.put_event(
                        {
                            "event_type": "request_failed",
                            "request_id": request_id,
                            "timestamp": time.time(),
                            "data": {"error_type": type(e).__name__, "error_message": str(e)},
                        }
                    )
                    raise

            return generate

        self.do_hook([AsyncLLMEngine.generate], engine_generate_maker)

        def iterate_with_cancellation_maker(ori_func):
            async def iterate_with_cancellation(iterator, is_cancelled, *args, **kwargs):
                request_id = cache_gen_2_req_id.get(id(iterator), None)
                print(f">>>> iterate_with_cancellation, {request_id = }")
                try:
                    async for out in ori_func(iterator, is_cancelled, *args, **kwargs):
                        yield out
                except Exception as e:
                    if request_id is not None:
                        pp.put_event(
                            {
                                "event_type": "request_failed",
                                "request_id": request_id,
                                "timestamp": time.time(),
                                "data": {"error_type": type(e).__name__, "error_message": str(e)},
                            }
                        )
                    raise
                finally:
                    if request_id is not None:
                        # 记录完成事件
                        pp.put_event(
                            {"event_type": "request_completed", "request_id": request_id, "timestamp": time.time(), "data": {}}
                        )
                        cache_gen_2_req_id.pop(id(iterator), None)

            return iterate_with_cancellation

        self.do_hook([iterate_with_cancellation], iterate_with_cancellation_maker, pname="generate")


all_hookers = [EngineRequestTrackerHook, SchedulerHook, WorkerExecuteHook, ServerGenerateHook]
