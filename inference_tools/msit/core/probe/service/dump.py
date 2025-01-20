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

from tqdm import tqdm

from msit.base import BaseService, Service, Scheduler, Component, Dict2Class
from msit.common.dirs import DirPool
from msit.common.exceptions import MsitException
from msit.common.log import logger, print_log_with_star
from msit.common.constants import DumpConst, PathConst, CompConst, MsgConst, CmdConst
from msit.core.probe.config_initiator import DumpConfig
from msit.core.probe.components import rivet_offline_model
from msit.utils.toolkits import get_name_and_ext, is_dir, is_file, is_saved_model_scene


@Service.register(CmdConst.DUMP)
class ServiceDump(BaseService):
    def __init__(self, config_path="", task="", model=None, step=[], dump_path="", args=None):
        if config_path or dump_path:
            config = DumpConfig(config_path).check_config(task, step, dump_path)
        elif args:
            config = DumpConfig(config_path).check_config(args=args)
        else:
            raise MsitException(
                MsgConst.REQUIRED_ARGU_MISSING, \
                "When using MSIT's Python interface for data dump, 'config_path' or 'dump_path' must be set."
            )
        self.cfg = Dict2Class(config)

    @property
    def is_offline_model(self):
        if len(self.cfg.exec) == 1:
            if is_file(self.cfg.exec[0]) and get_name_and_ext(self.cfg.exec[0])[1] in PathConst.SUFFIX_OFFLINE_MODEL:
                return True
            elif is_saved_model_scene(self.cfg.exec[0]):
                return True
        return False

    def run(self):
        print_log_with_star(f"The currently executing dump task is {self.cfg.task}.")
        if self.is_offline_model:
            rivet_offline_model(self.cfg)
        else:
            pass
        print_log_with_star("msit probe dump completed successfully.")
