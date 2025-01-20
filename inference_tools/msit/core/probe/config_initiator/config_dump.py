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

from argparse import Namespace

from msit.base import BaseConfig
from msit.common.validation import *
from msit.common.log import logger
from msit.common.constants import DumpConst


class DumpConfig(BaseConfig):
    def check_config(self, task: str=None, step: list=None, dump_path: str=None, args: Namespace=None):
        self.is_cmd = isinstance(args, Namespace)
        if self.is_cmd:
            logger.info("Configure parameters via the command line.")
        else:
            logger.info(f"Configure parameters via {self.config_path}.")
        
        self._update_config(self.config, DumpConst.TASK, args, DumpConst.TASK, task or DumpConst.STATISTICS)
        self._update_config(self.config, DumpConst.RANK, args, DumpConst.RANK, valid_rank_or_step(
            self.config.get(DumpConst.RANK, [])
        ))
        self._update_config(self.config, DumpConst.STEP, args, DumpConst.STEP, valid_rank_or_step(
            step or self.config.get(DumpConst.STEP, [])
        ))
        self._update_config(self.config, DumpConst.LEVEL, args, DumpConst.LEVEL, valid_dump_level(
            self.config.get(DumpConst.LEVEL, [DumpConst.LEVEL_L1])
        ))
        self._update_config(self.config, DumpConst.LOG_LEVEL, args, DumpConst.LOG_LEVEL, valid_log_level(
            self.config.get(DumpConst.LOG_LEVEL, MsgConst.INFO.lower())
        ))
        self._update_config(self.config, DumpConst.SEED, args, DumpConst.LEVEL, valid_seed(
            self.config.get(DumpConst.SEED)
        ))
        self.task_config = self.config[self.config.get(DumpConst.TASK)]
        self.config[self.config.get(DumpConst.TASK)] = self._check_task_dic(dump_path, args)
        return self.config

    def _update_config(self, dic, key, args, kk, value_from_cfg):
        value_from_args = getattr(args, kk, None)
        dic[key] = value_from_args if self.is_cmd else value_from_cfg

    def _check_task_dic(self, dump_path: str=None, args=None):
        self._update_config(self.task_config, DumpConst.EXEC, args, DumpConst.EXEC, valid_exec(
            self.task_config.get(DumpConst.EXEC, [])
        ))
        self._update_config(self.task_config, DumpConst.DUMP_PATH, args, DumpConst.DUMP_PATH, valid_dump_path(
            dump_path or self.task_config.get(DumpConst.DUMP_PATH, "./")
        ))
        self._update_config(self.task_config, DumpConst.DUMP_MODE, args, DumpConst.DUMP_MODE, valid_dump_mode(
            self.task_config.get(DumpConst.DUMP_MODE, "")
        ))
        self._update_config(self.task_config, DumpConst.DUMP_EXTRA, args, DumpConst.DUMP_EXTRA, valid_dump_extra(
            self.task_config.get(DumpConst.DUMP_EXTRA, [])
        ))
        self._update_config(self.task_config, DumpConst.DUMP_TIME, args, DumpConst.DUMP_TIME, valid_dump_time(
            self.task_config.get(DumpConst.DUMP_TIME, "")
        ))
        self._update_config(self.task_config, DumpConst.DUMP_LAST_LOGITS, args, DumpConst.DUMP_LAST_LOGITS, 
                            valid_dump_last_logits(self.task_config.get(DumpConst.DUMP_LAST_LOGITS, False)))
        self._update_config(self.task_config, DumpConst.DUMP_WEIGHT, args, DumpConst.DUMP_WEIGHT, valid_dump_weight(
            self.task_config.get(DumpConst.DUMP_WEIGHT, False)
        ))
        self._update_config(self.task_config, DumpConst.DEVICE, args, DumpConst.DEVICE, valid_device(
            self.task_config.get(DumpConst.DEVICE, "")
        ))
        self._update_config(self.task_config, DumpConst.INPUT_PATH, args, DumpConst.INPUT_PATH, valid_input_path(
            self.task_config.get(DumpConst.INPUT_PATH, [])
        ))
        self._update_config(self.task_config, DumpConst.INPUT_SHAPE, args, DumpConst.INPUT_SHAPE, valid_input_shape(
            self.task_config.get(DumpConst.INPUT_SHAPE, [])
        ))
        self._update_config(self.task_config, DumpConst.DYM_SHAPE_RANGE, args, DumpConst.DYM_SHAPE_RANGE, 
                            valid_dym_shape_range(self.task_config.get(DumpConst.DYM_SHAPE_RANGE, [])))
        return self.task_config
