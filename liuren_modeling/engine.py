# Copyright Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math
import time
from typing import Dict, List
import threading

import stime
from device import Device
from model import ModelConfig
from model_runner import ModelRunner
from request import Request, RequestState
from kv_cache_manager import KVCacheManager

logger = stime.get_logger(__name__)

MEM_LEFT_FOR_KV_CACHE = 40 * 1024 * 1024 # 40GB
MAX_TOKENS_BUDGET = 16384

class BatchScheduler:
    def __init__(self, model_runner: ModelRunner, kv_manager: KVCacheManager, model_config: ModelConfig):
        self.model_runner = model_runner
        self.kv_manager = kv_manager
        self.request_queue = stime.Queue(allow_anti_causality_put=True)
        self.batch_queue = stime.Queue()
        self._shutdown = threading.Event()
        self.batching_timeout = 0
        self.batching_thread = stime.Thread(target=self._batching_loop, daemon=True)
        self.runner_thread = stime.Thread(target=self._runner_loop, daemon=True)
        self.requests: Dict[int, Request] = {}
        self.requests_condition = stime.Condition()
        self.max_tokens_budget = MAX_TOKENS_BUDGET
        self.num_layers = model_config.kwargs.get("num_layers")
        if self.num_layers is None:
            raise ValueError("num_layers must be provided in model config")

    def add(self, request: Request):
        logger.debug(f"BatchScheduler adding {request}")
        self.request_queue.put(request)
        with self.requests_condition:
            self.requests[request.id] = request

    def run(self):
        self.batching_thread.start()
        self.runner_thread.start()

    def shutdown(self):
        """Gracefully stop the processing thread."""
        self._shutdown.set()
        self.request_queue.shutdown()
        self.batch_queue.shutdown()
        self.batching_thread.join() # wait for the thread to finish
        self.runner_thread.join()

    def get_work_load(self):
        res = 0
        with self.requests_condition:
            for request in self.requests.values():
                if request.state == RequestState.PREFILLING:
                    res += request.num_input_tokens
                elif request.state == RequestState.DECODING:
                    res += 1
        return res

    def _collect_batch(self):
        """Collect request batch and allocate resources for batched requests"""
        # Naively batch all the requests in the queue and assume resources are enough
        # TOBEDONE: use more complex batching policy

        logger.debug("Collecting batch")
        collected_num_computed_tokens = 0
        batch = []
        batched_request_ids = []
        while collected_num_computed_tokens < self.max_tokens_budget:
            request = self.request_queue.peek_due()
            if not request:
                break
            num_computed_tokens = 1 if request.state == RequestState.DECODING else request.num_input_tokens
            if collected_num_computed_tokens + num_computed_tokens > self.max_tokens_budget:
                break

            layer_id2num_new_tokens = {layer_id: num_computed_tokens for layer_id in range(self.num_layers)}
            if self.kv_manager.allocate_slots(request.id, layer_id2num_new_tokens):
                request = self.request_queue.get()
            else:
                # not enough space
                break
            batch.append(request)
            collected_num_computed_tokens += num_computed_tokens
        if not batch:
            now = stime.now()
            # move fast-forward num_timeout_waits times to get pass first_ts
            # this simulates the timeout wait and makes sure we get a batch
            # on the next collection call
            self.request_queue.wait_till_due(self.batching_timeout)
            logger.debug(
                f"No due requests, fast-forwarding from {now:.3f} to {stime.now():.3f}"
            )
        return batch
    
    def _batching_loop(self):
        """Threading target: collect requests into batches and process them."""
        try:
            while not self._shutdown.is_set():
                batch = self._collect_batch()
                if batch:
                    # put the batch into the batch queue for the runner thread to pick up
                    logger.debug(f"Collected batch size: {len(batch)} {[request.id for request in batch]}")
                    self.batch_queue.put(batch)
        except:
            logger.error(f"Unexpected exception in the batching loop", exc_info=True)
            raise

    def _postprocess_batch(self, batch: List[Request]):
        """
        Mark requests done and release resources
        Put incomplete requests back into the queue
        """
        continuous_batching_requests = []
        for request in batch:
            if request.state != RequestState.PREFILLING and request.state != RequestState.DECODING:
                raise ValueError("In _postprocess_batch, request.state should be PREFILLING or DECODING," \
                    " but get %s" % request.state)
            request.num_decoded_tokens += 1
            if request.num_decoded_tokens >= request.num_output_tokens:
                with self.requests_condition:
                    self.requests.pop(request.id)
                    self.requests_condition.notify_all()
                self.kv_manager.free(request.id)
                request.state = RequestState.DECODE_DONE

            if request.state == RequestState.PREFILLING:
                with self.requests_condition:
                    self.requests.pop(request.id)
                    self.requests_condition.notify_all()
                request.state = RequestState.PREFILL_DONE
            elif request.state == RequestState.DECODING:
                continuous_batching_requests.append(request)
            
        self.request_queue.put_items(continuous_batching_requests)

    def _runner_loop(self):
        try:
            while not self._shutdown.is_set():
                batch = self.batch_queue.get()
                if batch is None:
                    raise ValueError("In _runner_loop, batch is None")
                self.model_runner.process_batch(batch) # Process the batch
                self._postprocess_batch(batch)
        except:
            logger.error(f"Unexpected exception in the runner loop", exc_info=True)
            raise
    

class Engine:
    """
    Process request, PREFILLING --> PREFILL_DONE or DECODING --> DECODE_DONE
    """
    def __init__(self, devices: List[Device], dp_rank: int, model_config: ModelConfig):
        self.model_runner = ModelRunner(devices, dp_rank, model_config)
        self.kv_manager = self._create_kv_manager(model_config)
        self.batch_scheduler = BatchScheduler(self.model_runner, self.kv_manager, model_config)
        self.batch_scheduler.run()

    def handle(self, request: Request):
        logger.debug(f"Engine handling {request}")
        if request.state not in [RequestState.PREFILLING, RequestState.DECODING]:
            raise ValueError("Engine.handle failed, request.state should be PREFILLING or DECODING, "
                "but get request.state: %s" % request.state)
        self.batch_scheduler.add(request)

    def get_work_load(self) -> int:
        """
        work_load is an abstract score using to measure the inference work of engine
        """
        return self.batch_scheduler.get_work_load()

    def _create_kv_manager(self, model_config):
        head_dim = model_config.kwargs.get("head_dim")
        num_head = model_config.kwargs.get("num_heads")
        precision_bytes = model_config.kwargs.get("precision_bytes")
        if head_dim is None or num_head is None or precision_bytes is None:
            raise ValueError("head_dim, num_heads and precision_bytes must be set")
        mem_left_for_kv_cache = MEM_LEFT_FOR_KV_CACHE
        block_nums = mem_left_for_kv_cache // (2 * head_dim * num_head * precision_bytes)
        kv_manager = KVCacheManager(block_nums)
        return kv_manager


class EngineLoadBalancer:
    def __init__(self, engines: List[Engine]):
        self.engines = engines

    def select(self, request: Request) -> Engine:
        # greedily choose the instance having the least total number of input tokens to handle
        # TOBEDONE: we should expose metrics from the engine instead of exposing all the request instances
        # TOBEDONE: support heterogeneous instances
        work_loads = [engine.get_work_load() for engine in self.engines]
        min_value = min(work_loads)
        min_index = work_loads.index(min_value)
        return self.engines[min_index]
