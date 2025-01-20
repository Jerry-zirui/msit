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

from abc import ABC

from msit.common.dirs import DirPool
from msit.common.constants import PathConst, DumpConst
from msit.core.probe.base.dump_stat import DataStat
from msit.utils.io import save_json
from msit.utils.path import MsitPath
from msit.utils.toolkits import get_current_time, join_path, get_valid_name


class OfflineModelWriter(ABC):
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache_dump_json = {}
        self.cache_dump_json_size = 0
        self.max_cache_size = DumpConst.SIZE_10K
        self.dump_json = self.init_dump_json(task=cfg.task, level=DumpConst.LEVEL_L2)

    @staticmethod
    def generate_path(tensor_dir, tensor_name):
        tensor_path = MsitPath(join_path(tensor_dir, tensor_name), PathConst.FILE, "w", size_limitation=None, \
                               suffix=PathConst.SUFFIX_NPY).check(path_exist=False)
        return tensor_path

    @staticmethod
    def generate_name(name, input_or_output, node_id):
        name = "_".join([str(get_current_time(False, True)), get_valid_name(name), input_or_output, \
                  PathConst.INDEX+str(node_id)+PathConst.SUFFIX_NPY])
        return name

    def init_dump_json(self, **kwargs):
        self.cache_dump_json.update({
            DumpConst.TASK: kwargs.get(DumpConst.TASK, None), 
            DumpConst.LEVEL: kwargs.get(DumpConst.LEVEL, None), 
            DumpConst.ROUTE: kwargs.get(DumpConst.ROUTE, None), 
            DumpConst.DUMP_DATA_DIR: kwargs.get(DumpConst.DUMP_DATA_DIR, None), 
            DumpConst.DATA: {}
        })
        return self.cache_dump_json

    def save_stat(self, name=None, parent_node=None, args_name=None, np_data=None, last_save=False):
        if not last_save:
            self._update_dump_json(
                    self.cache_dump_json[DumpConst.DATA][get_valid_name(name)], parent_node, \
                    {get_valid_name(args_name): DataStat.collect_stats_for_numpy(np_data)}
                )
        else:
            self._save_dump_json()

    def _update_dump_json(self, dump_dic, parent_node, kwargs: dict):
        if parent_node not in dump_dic:
            dump_dic[parent_node] = {}
        dump_dic[parent_node].update(kwargs)
        self.cache_dump_json_size += len(str(kwargs).encode("utf-8"))
        if self.cache_dump_json_size >= self.max_cache_size:
            self._save_dump_json()
            self.cache_dump_json_size = 0
        else:
            pass

    def _save_dump_json(self):
        dump_json_path = join_path(DirPool.get_dump_dir(), DumpConst.DUMP_JSON)
        save_json(self.cache_dump_json, dump_json_path, indent=4)
