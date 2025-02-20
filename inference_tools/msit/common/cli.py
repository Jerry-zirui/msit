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

from argparse import ArgumentParser

from msit.utils.log import logger
from msit.utils.constants import CmdConst, DumpConst
from msit.base import Service, MsitCommand
from msit.core.probe.cli.command_probe import ProbeCommand


class MainCommand(MsitCommand):
    def __init__(self):
        super().__init__(prog_name=CmdConst.MSIT)
        self.parser = ArgumentParser(description=CmdConst.DESCRIPTION, formatter_class=self.formatter_class)
        self.subparser = self.parser.add_subparsers(dest=CmdConst.L2COMMAND)
        self.add_subcommand_level = CmdConst.CMD_LEVEL_2

    def register(self):
        if self.input_keyword == CmdConst.PROBE:
            ProbeCommand().register(self.subparser)
        elif self.input_keyword == CmdConst.SURGEON:
            pass
        else:
            self.subparser.add_parser(CmdConst.PROBE, help=CmdConst.HELP_PROBE)
            self.subparser.add_parser(CmdConst.SURGEON, help=CmdConst.HELP_SURGEON)

    def execute(self, args):
        if hasattr(args, "log_level"):
            logger.set_level(args.log_level)
        else:
            self.parser.print_help()
        if args.L2command == CmdConst.PROBE:
            if args.L3command == CmdConst.DUMP:
                if args.task == DumpConst.STATISTICS:
                    Service.get(DumpConst.STATISTICS)(args=args).run()
                elif args.task == DumpConst.TENSOR:
                    Service.get(DumpConst.TENSOR)(args=args).run()
                else:
                    pass

    def parse_args(self):
        return self.parser.parse_args()
