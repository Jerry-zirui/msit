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

from datetime import datetime

from msit.utils.path import make_dir
from msit.utils.exceptions import MsitException
from msit.utils.log import logger, get_current_timestamp
from msit.utils.constants import DumpConst, PathConst, MsgConst
from msit.utils.toolkits import join_path, is_dir, get_basename_from_path, timestamp_sync, get_rank


class DirPool:
    msit_path = input_dir = model_dir = step_dir = rank_dir = tensor_dir = None

    @classmethod
    def make_msit_dir(cls, path: str):
        timestamp = get_current_timestamp(used_for_log=False)
        timestamp = timestamp_sync(timestamp)
        formatted_date = datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S")
        cls.msit_path = join_path(path, f"msit_{formatted_date}/")
        make_dir(cls.msit_path)

    @classmethod
    def get_msit_dir(cls):
        if cls.msit_path:
            return cls.msit_path
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Dump dir has not been set.")

    @classmethod
    def make_model_dir(cls):
        cls.model_dir = join_path(cls.get_msit_dir(), PathConst.SUBDIR_MODEL)
        if not is_dir(cls.model_dir):
            make_dir(cls.model_dir)

    @classmethod
    def get_model_dir(cls):
        if cls.model_dir:
            return cls.model_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Model dir has not been set.")

    @classmethod
    def get_uninfer_model_path(cls, model_path: str):
        save_name = DumpConst.NEW_ + get_basename_from_path(model_path)
        uninfer_model_path = join_path(cls.get_model_dir(), save_name)
        return uninfer_model_path

    @classmethod
    def make_step_dir(cls, current_iter: int):
        cls.step_dir = join_path(cls.get_msit_dir(), f"{PathConst.SUBDIR_STEP}{current_iter}")
        make_dir(cls.step_dir)

    @classmethod
    def get_step_dir(cls):
        if cls.step_dir:
            logger.info(f"Step dir has switched to {cls.step_dir}.")
            return cls.step_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Step dir has not been set.")

    @classmethod
    def make_rank_dir(cls):
        current_rank = get_rank()
        cls.rank_dir = join_path(cls.get_step_dir(), f"{PathConst.SUBDIR_RANK}{current_rank}")
        make_dir(cls.rank_dir)

    @classmethod
    def get_rank_dir(cls):
        if cls.rank_dir:
            return cls.rank_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Rank dir has not been set.")

    @classmethod
    def make_input_dir(cls):
        cls.input_dir = join_path(cls.get_rank_dir(), PathConst.SUBDIR_INPUT)
        make_dir(cls.input_dir)

    @classmethod
    def get_input_dir(cls):
        if cls.input_dir:
            return cls.input_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Input dir has not been set.")

    @classmethod
    def make_tensor_dir(cls):
        cls.tensor_dir = join_path(cls.get_rank_dir(), PathConst.SUBDIR_TENSOR)
        make_dir(cls.tensor_dir)

    @classmethod
    def get_tensor_dir(cls):
        if cls.tensor_dir:
            return cls.tensor_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Tensor dir has not been set.")
