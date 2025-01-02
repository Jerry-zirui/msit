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

import os
from functools import wraps

from msit.common.exceptions import MsitException


class DependencyManager:
    def __init__(self):
        self._tf = None
        self._RewriterConfig = None
        self._torch = None
        self._npu_device = None

    def safely_import(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except ImportError:
                return None
        return wrapper

    def temporary_tf_log_level(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            original_log_level = os.environ.get("TF_CPP_MIN_LOG_LEVEL", "0")
            os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # 在导入TF包前，修改TF日志等级，仅打印warning和error
            res = func(*args, **kwargs)
            os.environ["TF_CPP_MIN_LOG_LEVEL"] = original_log_level
            return res
        return wrapper

    @safely_import
    @temporary_tf_log_level
    def import_tensorflow(self):
        import tensorflow as tf
        if tf.__version__ != "2.6.5":
            raise MsitException("[ERROR] Incompatible versions.", "Currently only supports TensorFlow v2.6.5.")
        from tensorflow.core.protobuf.rewriter_config_pb2 import RewriterConfig
        self._tf = tf
        self._RewriterConfig = RewriterConfig
        return tf, RewriterConfig

    @safely_import
    def import_torch(self):
        import torch as tch
        self._torch = tch
        return tch

    @safely_import
    def import_npu_device(self):
        import npu_device as nd
        self._npu_device = nd
        return nd

    def get_tensorflow(self):
        if self._tf is None:
            return self.import_tensorflow()
        return self._tf, getattr(self, "_RewriterConfig", None)

    def get_torch(self):
        if self._torch is None:
            return self.import_torch()
        return self._torch

    def get_rank_for_pytorch(self):
        self.get_torch()
        if self._torch is not None and self._torch.distributed.is_initialized():
            return self._torch.distributed.get_rank()
        return ""

    def get_npu_device(self):
        if self._npu_device is None:
            return self.import_npu_device()
        return self._npu_device


dependent = DependencyManager()
