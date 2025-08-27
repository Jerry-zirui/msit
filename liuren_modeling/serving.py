# serving.py
# Copyright Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Dict, List
import threading
import logging
from abc import ABC, abstractmethod

import config
from engine import Engine
from instance import InstanceLoadBalancer, Instance
from request import Request, RequestState
import stime
from utils import initialize_decode_instance_request, initialize_prefill_instance_request

logger = stime.get_logger(__name__)


class Serving(ABC):
    """
    The abstract class for inference request serving.

    Requests could come from either the client side (an initial request) or some server instance such as 
    Prefill instance which has completed prefill and wants to hand over the request to the Decode instance.
    Serving is responsible for picking the right server instances to dispatch to according
    to a pre-defined policy.
    """
    def __init__(self):
        self.requests: Dict[int, Request] = {}
        self.requests_condition = stime.Condition()

    @abstractmethod
    def serve(self, args, **kwargs) -> None:
        """
        Serves a request.
        """
        raise NotImplementedError

    def join(self):
        """Wait for all the requests to complete, i.e., self.requests is empty"""
        with self.requests_condition:
            self.requests_condition.wait_for(lambda: len(self.requests) == 0)

    def _complete_serve_callback(self, request: Request):
        """Completed serving"""
        logger.debug("Completed serving %s", request)
        with self.requests_condition:
            if request.id not in self.requests:
                raise ValueError("request.id not in self.requests")
        if request.state != RequestState.DECODE_DONE:
            raise ValueError("request.state != RequestState.DECODE_DONE")

        # We should return the result to the client, but we do not simulate it here
        with self.requests_condition:
            self.requests.pop(request.id)
            self.requests_condition.notify_all()


class PdDisaggregationServing(Serving):
    """
    P/D disaggregation case

    The overall request serving flow looks like below:
    Requests are duplicated and sent to two instances:
    - Prefill instance:
        - Prefill instance handles the prefilling period inference
        - After prefilling is done, the requests' kv cache is sent to kv_transfer
    - Decode instance:
        - Decode instance handles the request with state WAITING_FOR_REMOTE_KVS
        - After kv cache is received, decode instance process the rest inference tasks
    """

    def __init__(self, prefill_instances: List[Instance], decode_instances: List[Instance]):
        # TOBEDONEL use InstanceGroup to group these prefill and decode instances, pass InstanceGroup to Serving
        super().__init__()
        self.prefill_instances = prefill_instances
        self.decode_instances = decode_instances

        self.prefill_balancer = InstanceLoadBalancer(prefill_instances)
        self.decode_balancer = InstanceLoadBalancer(decode_instances)

    def _before_serve_pd_requests(self, request_prefill, request_decode):
        """
        process request, LEAVES_CLIENT --> ARRIVES_SERVER.
        """
        if request_prefill.state != RequestState.LEAVES_CLIENT:
            raise ValueError("request_prefill.state != RequestState.LEAVES_CLIENT")
        if request_decode.state != RequestState.LEAVES_CLIENT:
            raise ValueError("request_decode.state != RequestState.LEAVES_CLIENT")
        request_prefill.state = RequestState.ARRIVES_SERVER
        request_decode.state = RequestState.ARRIVES_SERVER
        logger.debug("Start serving %s", request_prefill)
        with self.requests_condition:
            if request_prefill.id in self.requests:
                raise ValueError("request.id in self.requests")
            # TOBEDONE: stop serving new requests if concurrency
            #       is already reached.
            self.requests[request_prefill.id] = request_prefill

    def serve(self, request_prefill, request_decode):
        """Handle the request from the client side"""
        self._before_serve_pd_requests(request_prefill, request_decode)
        
        initialize_prefill_instance_request(request_prefill)
        initialize_decode_instance_request(request_decode)

        request_decode.decode_done_signal.connect(self._complete_serve_callback)

        decode_instance = self.decode_balancer.select()
        decode_instance.handle(request_decode)
        prefill_instance = self.prefill_balancer.select()
        prefill_instance.handle(request_prefill)


class PdAggregationServing(Serving):
    """
    P/D aggregation case

    The overall request serving flow looks like below:
    Requests are firstly dispatched to a server instance, then the instance dispatches the requests to
    an Engine which corresponds to a Data-Parallel partition. 
    Then the Engine schedule the incoming requests to waiting queue or running queue.
    After the requests are scheduled to running queue, the ModelRunner will start to execute the requests.
    
    """
    def __init__(self, prefill_decode_instances: List[Instance]):
        # TOBEDONEL use InstanceGroup to group these prefill and decode instances, pass InstanceGroup to Serving
        super().__init__()
        self.prefill_decode_instances = prefill_decode_instances
        self.prefill_decode_balancer = InstanceLoadBalancer(prefill_decode_instances)

    def serve(self, request: Request):
        """Handle the request from the client side"""
        self._before_serve(request)

        request.decode_done_signal.connect(self._complete_serve_callback)

        prefill_decode_instance = self.prefill_decode_balancer.select()
        prefill_decode_instance.handle(request)

    def _before_serve(self, request: Request):
        """
        process request, LEAVES_CLIENT --> ARRIVES_SERVER. Same for all kinds of serving
        """
        if request.state != RequestState.LEAVES_CLIENT:
            raise ValueError("request.state != RequestState.LEAVES_CLIENT")
        request.state = RequestState.ARRIVES_SERVER
        logger.debug("Start serving %s", request)
        with self.requests_condition:
            if request.id in self.requests:
                raise ValueError("request.id in self.requests")
            # TOBEDONE: stop serving new requests if concurrency
            #       is already reached.
            self.requests[request.id] = request