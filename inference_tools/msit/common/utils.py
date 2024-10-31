# Copyright (c) 2023-2023 Huawei Technologies Co., Ltd.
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
from sys import stdout, argv
from time import strftime, localtime
from abc import ABC, abstractmethod

from msit.common.const import Const, MsgConst
from msit.common.exceptions import MsitException


def get_pid():
    return os.getpid()

def get_current_time(used_for_log=True):
    if used_for_log:
        return strftime("%Y-%m-%d %H:%M:%S", localtime())
    else:
        return strftime("%Y%m%d_%H%M%S", localtime())

def stdout_flush():
    stdout.flush()


class MsitCommand(ABC):
    @abstractmethod
    def add_arguments(self, parser):
        pass

    @abstractmethod
    def execute(self, args):
        pass


class Subcommands:
    subcommand = argv[1] if len(argv) > 1 else None

    @classmethod
    def register(cls, subcommands, subparsers):
        subcommand_list = list(Const.SUBCOMMANDS.keys())
        if cls.subcommand in Const.help:
            for subcommand, help_info in Const.SUBCOMMANDS.items():
                subparsers.add_parser(subcommand, help=help_info)
            return 
        elif cls.subcommand not in subcommand_list:
            raise MsitException(MsgConst.INVALID_ARGU, 
                                f"Sub-command must be one of these {subcommand_list}; currently: {cls.subcommand}.")
        else:
            subcommands.get(cls.subcommand).add_arguments(subparsers)
