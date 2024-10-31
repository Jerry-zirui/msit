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

from argparse import RawTextHelpFormatter

from msit.common.log import MsitLogger
from msit.common.const import Const
from msit.common.utils import MsitCommand, get_current_time


class OpcheckCommand(MsitCommand):
    @staticmethod
    def add_arguments(subparsers):
        parser = subparsers.add_parser("opcheck", help=Const.SUBCOMMANDS.get("opcheck"), \
                                       formatter_class=RawTextHelpFormatter)

        
        parser.set_defaults(func=OpcheckCommand.execute)

    @staticmethod
    def execute(args):
        print("Executing opcheck with parameters:", args)
