#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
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

import importlib
import logging
from types import ModuleType
from typing import Optional

from packaging import version

from msmodelslim import logger


class KIAManager:
    MAX_VERSION: str = "9999.9999.9999"
    KIA_MODULE: Optional[ModuleType] = None
    INITIALIZED: bool = False

    @classmethod
    def init_module(cls):
        if cls.INITIALIZED:
            return

        if cls.KIA_MODULE is not None:
            return

        try:
            cls.KIA_MODULE = importlib.import_module("..impl", __name__)
        except ImportError as e:
            logger.warning(
                f"[Core] Load KIA module failed, please check if the kia_impl package is installed, exception info : {e}")

        cls.INITIALIZED = True

    @classmethod
    def get_module(cls) -> ModuleType:
        KIAManager.init_module()
        return cls.KIA_MODULE

    @classmethod
    def get_version(cls) -> str:
        KIAManager.init_module()
        return cls.KIA_MODULE.__version__ if cls.KIA_MODULE is not None else "0.0.0"

    @classmethod
    def require_version(cls, min_version: str, max_version: str = MAX_VERSION, throw_when_define: bool = False):

        """
        检查KIA版本是否满足要求。
        
        通过装饰器，可以在函数定义、函数运行两个阶段检查版本是否符合要求。
        
        在定义函数阶段，如果版本不满足要求，会抛出ImportError异常。

        在函数运行阶段，如果版本不满足要求，会抛出RuntimeError异常。
        
        Args:
            min_version: 最小版本
            max_version: 最大版本
            throw_when_define: 函数定义阶段，是否在版本不满足时抛出异常

        Raises:
            ImportError: 函数定义阶段，版本不满足时抛出异常
            RuntimeError: 函数运行阶段，版本不满足时抛出异常
        """

        KIAManager.init_module()

        def decorator(func):

            kia_version = version.parse(cls.get_version())
            func_name = func.__name__

            # Function Introduce Check

            if kia_version < version.parse(min_version) or kia_version > version.parse(max_version):
                if throw_when_define:
                    raise ImportError(
                        f"Trying to introduce function {func_name}, "
                        f"which requires KIA version {min_version}-{max_version}, "
                        f"but the current KIA version is {cls.get_version()}"
                    )
                else:
                    logging.warning(
                        f"Trying to introduce function {func_name}, "
                        f"which requires KIA version {min_version}-{max_version}, "
                        f"but the current KIA version is {cls.get_version()}"
                    )

            def wrapped_func(*args, **kwargs):

                # Runtime Check

                if kia_version < version.parse(min_version) or kia_version > version.parse(max_version):
                    raise RuntimeError(
                        f"Trying to invoke function {func_name}, "
                        f"which requires KIA version {min_version}-{max_version}, "
                        f"but the current KIA version is {cls.get_version()}"
                    )

                return func(*args, **kwargs)

            return wrapped_func

        return decorator
