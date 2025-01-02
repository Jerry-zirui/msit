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

import numpy as np

from msit.utils.io import save_json
from msit.utils.path import MsitPath
from msit.utils.toolkits import get_current_time
from msit.core.probe.base.dump_stat import DataStat
from msit.common.dirs import DirPool
from msit.common.exceptions import MsitException
from msit.common.constants import PathConst, DumpConst, MsgConst


class DataWriter:
    cache_dump_json = {}
    cache_dump_json_size = 0
    max_cache_size = DumpConst.SIZE_10K

    def __init__(self, args):
        self.args = args

    @staticmethod
    def is_ndarray(npy_data):
        if isinstance(npy_data, np.ndarray):
            return True
        return False

    @staticmethod
    def get_valid_name(name: str):
        if name and name[0] == "/":
            name = name.lstrip("/")
        return name.replace(".", "_").replace("/", "_")

    @staticmethod
    def generate_path(tensor_dir, tensor_name):
        tensor_path = MsitPath(os.path.join(tensor_dir, tensor_name), PathConst.FILE, "w", size_limitation=None, \
                               suffix=PathConst.SUFFIX_NPY).check()
        return tensor_path

    @classmethod
    def init_dump_json(cls, **kwargs):
        cls.cache_dump_json.update({
            DumpConst.TASK: kwargs.get(DumpConst.TASK, None),
            DumpConst.LEVEL: kwargs.get(DumpConst.LEVEL, None),
            DumpConst.DUMP_DATA_DIR: kwargs.get(DumpConst.DUMP_DATA_DIR, None),
            DumpConst.DATA: {}
        })
        return cls.cache_dump_json

    @classmethod
    def save_stat(cls, name=None, parent_node=None, args_name=None, np_data=None, last_save=False):
        if not last_save:
            if cls.is_ndarray(np_data):
                cls._update_dump_json(
                    cls.cache_dump_json[DumpConst.DATA][cls.get_valid_name(name)], parent_node, \
                    {cls.get_valid_name(args_name): DataStat.collect_stats_for_numpy(np_data)}
                )
            else:
                raise MsitException(MsgConst.INVALID_DATA_TYPE, \
                                    "Supports calculations and statistics only for NumPy data formats.")
        else:
            cls._save_dump_json()

    @classmethod
    def generate_name(cls, name, input_or_output, node_id):
        name = "_".join([str(get_current_time(False, True)), cls.get_valid_name(name), input_or_output, \
                  PathConst.INDEX+str(node_id)+PathConst.SUFFIX_NPY])
        return name

    @classmethod
    def _update_dump_json(cls, dump_dic, parent_node, kwargs: dict):
        if parent_node not in dump_dic:
            dump_dic[parent_node] = {}
        dump_dic[parent_node].update(kwargs)
        cls.cache_dump_json_size += len(str(kwargs).encode("utf-8"))
        if cls.cache_dump_json_size >= cls.max_cache_size:
            cls._save_dump_json()
            cls.cache_dump_json_size = 0
        else:
            pass

    @classmethod
    def _save_dump_json(cls):
        dump_json_path = os.path.join(DirPool.get_dump_dir(), DumpConst.DUMP_JSON)
        save_json(cls.cache_dump_json, dump_json_path, indent=4)
