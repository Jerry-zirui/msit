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

from msit.utils.path import make_dir
from msit.utils.toolkits import get_current_time
from msit.common.dependencies import dependent
from msit.common.exceptions import MsitException
from msit.common.constants import DumpConst, PathConst, MsgConst


class DirPool:
    dump_path = input_dir = model_dir = tensor_dir = rank_dir = None

    @classmethod
    def make_dump_dir(cls, path, shape_dic: dict):
        shape_list = []
        for shape in shape_dic.values():
            shape_list.append("_".join(list(map(str, shape))))
        salt = "_".join(shape_list)
        cls.dump_path = os.path.join(path, f"msit_dump_inshape_{salt}_{get_current_time(used_for_log=False)}/")
        make_dir(cls.dump_path)

    @classmethod
    def get_dump_dir(cls):
        if cls.dump_path:
            return cls.dump_path
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Dump dir has not been set.")

    @classmethod
    def make_input_dir(cls):
        cls.input_dir = os.path.join(cls.get_dump_dir(), PathConst.SUBDIR_INPUT)
        make_dir(cls.input_dir)

    @classmethod
    def get_input_dir(cls):
        if cls.input_dir:
            return cls.input_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Input dir has not been set.")

    @classmethod
    def make_model_dir(cls):
        cls.model_dir = os.path.join(cls.get_dump_dir(), PathConst.SUBDIR_MODEL)
        make_dir(cls.model_dir)

    @classmethod
    def get_model_dir(cls):
        if cls.model_dir:
            return cls.model_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Model dir has not been set.")

    @classmethod
    def get_new_model_path(cls, model_path):
        save_name = DumpConst.NEW_ + os.path.basename(model_path)
        new_model_path = os.path.join(cls.get_model_dir(), save_name)
        return new_model_path

    @classmethod
    def make_tensor_dir(cls):
        cls.tensor_dir = os.path.join(cls.get_dump_dir(), PathConst.SUBDIR_TENSOR)
        make_dir(cls.tensor_dir)

    @classmethod
    def get_tensor_dir(cls):
        if cls.tensor_dir:
            return cls.tensor_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Tensor dir has not been set.")

    @classmethod
    def make_rank_dir(cls):
        current_rank = dependent.get_rank_for_pytorch()
        cls.rank_dir = os.path.join(cls.tensor_dir, f"{PathConst.SUBDIR_RANK}{current_rank}")
        make_dir(cls.rank_dir)

    @classmethod
    def get_rank_dir(cls):
        if cls.rank_dir:
            return cls.rank_dir
        else:
            raise MsitException(MsgConst.PATH_NOT_FOUND, "Rank dir has not been set.")
