# Copyright Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import copy
from request import RequestState, Request

def initialize_prefill_instance_request(request):
    request.need_send_kv_transfer = True

def initialize_decode_instance_request(request):
    request.need_receive_kv_transfer = True
    request._state = RequestState.WAITING_FOR_REMOTE_KVS
    request.num_current_need_computed_tokens = 1