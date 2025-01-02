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

from time import sleep, time
from subprocess import Popen, PIPE, STDOUT
from argparse import ArgumentParser, RawTextHelpFormatter

from msit.base.cmd import MsitCommand
from msit.utils.toolkits import filter_cmd
from msit.common.log import logger
from msit.common.exceptions import MsitException
from msit.common.constants import CmdConst, MsgConst
from msit.core.probe.cli.command_probe import ProbeCommand


class MainCommand(MsitCommand):
    def __init__(self):
        super().__init__(prog_name=CmdConst.MSIT)
        self.parser = ArgumentParser(description=CmdConst.DESCRIPTION, formatter_class=RawTextHelpFormatter)
        self.subparsers = self.parser.add_subparsers(dest=CmdConst.COMMAND)
        self.add_subcommand_level = CmdConst.CMD_LEVEL_2

    def add_arguments(self):
        if self.input_keyword == CmdConst.PROBE:
            self.add_subcommand(ProbeCommand())
        elif self.input_keyword == CmdConst.SURGEON:
            pass
        else:
            self.subparsers.add_parser(CmdConst.PROBE, help=CmdConst.HELP_PROBE)
            self.subparsers.add_parser(CmdConst.SURGEON, help=CmdConst.HELP_SURGEON)

    def parse_args(self):
        return self.parser.parse_args()


def run_subprocess(cmd, check_interval=1, capture_output=False):
    if not isinstance(cmd, list):
        raise MsitException(MsgConst.INVALID_DATA_TYPE, "Command must be a list of strings.")
    cmd = filter_cmd(cmd, CmdConst.INVALID_CHARS)
    process = Popen(cmd, stdout=(PIPE if capture_output else None), stderr=STDOUT, text=True, shell=False)
    output = [] if capture_output else None
    start_time = time()
    try:
        while process.poll() is None:
            elapsed_time = time() - start_time
            if elapsed_time > 5:
                check_interval = min(check_interval * 2, 300)
            if capture_output:
                output_chunk = process.stdout.read()
                if output_chunk:
                    output.append(output_chunk)
            logger.info(
                f"Running sub-process..., elapsed_time={elapsed_time:.1f}s, next check in {check_interval} seconds."
            )
            sleep(check_interval)
        if process.returncode != 0:
            raise MsitException(MsgConst.SUBPROCESS_FAILED, f"Failed to execute command: {' '.join(cmd)}.")
        if capture_output:
            return "".join(output)
        return None
    except Exception as e:
        process.terminate()
        raise MsitException(MsgConst.SUBPROCESS_FAILED, f"Failed to execute command: {' '.join(cmd)}.") from e
    finally:
        if capture_output and process.stdout:
            process.stdout.close()
