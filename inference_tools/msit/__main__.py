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

from argparse import ArgumentParser, RawTextHelpFormatter

from msit.common.const import Const
from msit.common.utils import Subcommands
from msit.core.__init__ import all_subcommands


def main():
    parser = ArgumentParser(prog="msit", description=Const.DESCRIPTION, formatter_class=RawTextHelpFormatter)
    subparsers = parser.add_subparsers()
    Subcommands.register(all_subcommands, subparsers)
    args = parser.parse_args()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()