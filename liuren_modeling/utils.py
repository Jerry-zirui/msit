# Copyright Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import copy
from request import RequestState

def copy_and_wrap_req_prefill(request):
    copied_request = copy.deepcopy(request)
    copied_request.need_send_kv_transfer = True
    return copied_request

def copy_and_wrap_req_decode(request):
    copied_request = copy.deepcopy(request)
    copied_request.need_receive_kv_transfer = True
    copied_request._state = RequestState.WAITING_FOR_REMOTE_KVS
    copied_request.num_current_need_computed_tokens = 1
    return copied_request