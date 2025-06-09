#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import os
from functools import partial

import torch.distributed as dist
import torch.multiprocessing as mp


def setup_distributed(rank, world_size):
    """设置分布式环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def cleanup_distributed():
    """清理分布式环境"""
    dist.destroy_process_group()


def _distributed_worker(rank, world_size, test_func):
    setup_distributed(rank, world_size)
    try:
        test_func()
    finally:
        cleanup_distributed()


def run_distributed_test(test_func, world_size=2, *args, **kwargs):
    """
    分布式测试装饰器
    
    Args:
        test_func (function): 需要分布式测试的函数
        world_size (int): 分布式进程数量，默认为2
        *args: 传递给测试函数的参数
        **kwargs: 传递给测试函数的关键字参数
    """
    # 使用 partial 创建一个新的函数，预先绑定所有参数
    bound_test_func = partial(test_func, *args, **kwargs)

    mp.spawn(
        _distributed_worker,
        args=(world_size, bound_test_func),
        nprocs=world_size,
        join=True
    )
