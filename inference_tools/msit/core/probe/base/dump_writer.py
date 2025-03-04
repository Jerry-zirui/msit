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

from inspect import stack

from msit.common.dirs import DirPool
from msit.common.stat import DataStat
from msit.utils.path import MsitPath
from msit.utils.log import get_current_timestamp, logger
from msit.utils.io import save_json, save_npy
from msit.utils.constants import PathConst, DumpConst
from msit.utils.toolkits import join_path, get_valid_name


class WriterDump:
    def __init__(self):
        self.max_cache_size = DumpConst.SIZE_1M
        self.cache_dump_json = {}
        self.cache_dump_json_size = 0
        self.dump_json = self.init_dump_json()
        self.cache_stack_json = {}
        self.cache_stack_json_size = 0

    @staticmethod
    def generate_path(tensor_dir, tensor_name):
        tensor_path = MsitPath(join_path(tensor_dir, tensor_name), PathConst.FILE, "w", size_limitation=None, \
                               suffix=PathConst.SUFFIX_NPY).check(path_exist=False)
        return tensor_path

    @staticmethod
    def generate_name(name, in_out, node_id):
        name = ".".join(
            [str(get_current_timestamp(False, True)), get_valid_name(name), in_out, str(node_id), PathConst.SUFFIX_NPY]
        )
        return name

    @staticmethod
    def call_stack(name: str):
        try:
            _stack = stack()[:5]
        except Exception as e:
            logger.warning(f"The call stack of {name} failed to retrieve, {e}.")
            _stack = None
        stack_str = []
        if _stack:
            for _, path, line, func, code, _ in _stack:
                if not code:
                    continue
                stack_line = f"File {path}, line {str(line)}, in {func}, \n {code[0].strip()}"
                stack_str.append(stack_line)
        else:
            stack_str.append(DumpConst.WITHOUT_CALL_STACK)
        stack_info = {name: stack_str}
        return stack_info

    def init_dump_json(self, **kwargs):
        self.cache_dump_json.update({
            DumpConst.TASK: kwargs.get(DumpConst.TASK, None), 
            DumpConst.LEVEL: kwargs.get(DumpConst.LEVEL, None), 
            DumpConst.FRAMEWORK: kwargs.get(DumpConst.FRAMEWORK, None), 
            DumpConst.DUMP_DATA_DIR: kwargs.get(DumpConst.DUMP_DATA_DIR, None), 
            DumpConst.DATA: {}
        })
        return self.cache_dump_json

    def update_stat(self, name=None, in_out=None, args_name=None, np_data=None):
        self._update_dump_json(
            self.cache_dump_json[DumpConst.DATA][get_valid_name(name)], in_out, \
            {**{DumpConst.NAME: get_valid_name(args_name)}, **DataStat.collect_stats_for_numpy(np_data)}
        )

    def update_stack(self, name):
        self.cache_stack_json.update(self.call_stack(get_valid_name(name)))
        self.cache_stack_json_size += len(str(self.cache_stack_json).encode("utf-8"))
        if self.cache_stack_json_size >= self.max_cache_size:
            self._save_stack_json()
            self.cache_stack_json_size = 0

    def flush_remaining_cache(self):
        if self.cache_dump_json_size > 0:
            self._save_dump_json()
            self.cache_dump_json_size = 0
        if self.cache_stack_json_size > 0:
            self._save_stack_json()
            self.cache_stack_json_size = 0

    def _update_dump_json(self, dump_dic, in_out, kwargs: dict):
        if in_out not in dump_dic:
            dump_dic[in_out] = []
        dump_dic.get(in_out).append(kwargs)
        self.cache_dump_json_size += len(str(kwargs).encode("utf-8"))
        if self.cache_dump_json_size >= self.max_cache_size:
            self._save_dump_json()
            self.cache_dump_json_size = 0

    def _save_dump_json(self):
        dump_json_path = join_path(DirPool.get_rank_dir(), DumpConst.DUMP_JSON)
        save_json(self.cache_dump_json, dump_json_path, indent=4)
    
    def _save_stack_json(self):
        stack_json_path = join_path(DirPool.get_rank_dir(), DumpConst.STACK_JSON)
        save_json(self.cache_stack_json, stack_json_path, indent=4)

    def _save_tensor_data(self, name, in_out, ind, npy_data):
        DirPool.make_tensor_dir()
        self.cache_dump_json[DumpConst.DUMP_DATA_DIR] = DirPool.get_tensor_dir()
        file_name = self.generate_name(name, in_out, ind)
        self.output_tensor_path = self.generate_path(DirPool.get_tensor_dir(), file_name)
        save_npy(npy_data, self.output_tensor_path)
