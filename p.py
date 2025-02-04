#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2012-2024. All rights reserved.

try:
    import functools
    from ms_service_profiler import Profiler, Level
    from .mindie_log import logger
    
    def no_error(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as err:
                logger.debug(f"[prof error] {err}")
                return None
        return wrapper

    @no_error
    def span_start(name):
        return Profiler(Level.INFO).span_start(name)

    @no_error
    def span_end(prof):
        return prof.span_end()

    @no_error
    def span_req(prof, req_list):
        return prof.res([{"rid": rid} for rid in req_list])

except ImportError:

    def span_start(name):
        return 0

    def span_end(prof):
        pass

    def span_req(prof, req_list):
        pass
