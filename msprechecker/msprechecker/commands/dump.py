# -*- coding: utf-8 -*-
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
import json

from msguard import Rule
from msguard.security import open_s

from ..collectors import (
    EnvCollector, SysCollector, ConfigCollector,
    AscendCollector, HCCLCollector, PingCollector
)


def dump_handler(args):
    args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
    config_type_to_path = {
        'user_config': args.user_config_path,
        'mindie_env': args.mindie_env_path,
        'mies_config': args.mies_config_path,
        'model_config': args.model_config_path,
        'rank_table': args.rank_table_path
    }

    dump_info = {}
    dump_info['env'] = EnvCollector(args.filter).collect()
    dump_info['sys'] = SysCollector().collect()
    dump_info['conf'] = {}
    for config_type, config_path in config_type_to_path.items():
        dump_info['conf'][config_type] = ConfigCollector(config_path).collect()

    dump_info['ascend'] = AscendCollector().collect()
    dump_info['hccl'] = HCCLCollector().collect()

    if Rule.input_file_read.is_satisfied_by(args.rank_table_path):
        dump_info['network'] = PingCollector(args.rank_table_path).collect()

    with open_s(args.output_path, "w") as f:
        json.dump(dump_info, f, indent=4)


def setup_dump_parser(subparsers):
    cmd_name = "dump"

    dump_parser = subparsers.add_parser(
        cmd_name,
        usage=f"msprechecker {cmd_name} OPTIONS... --output-path <PATH>",
        description="Dump the current context for later comparison",
        epilog="Example: "
        f"msprechecker {cmd_name} --user-config-path user_config.json"
        " --mindie-env-path mindie_env.json"
        " --rank-table hccl_2s_16p.json"
        " --weight-dir ./DeepSeek --output-path out.json",
        help="Dump the current context for later comparison",
    )

    dump_parser.add_argument("--output-path", default="./msprechecker_dumped")

    extra_group = dump_parser.add_argument_group("Extra Options")
    extra_group.add_argument("--filter", action="store_true")
    extra_group.add_argument("--user-config-path")
    extra_group.add_argument("--mindie-env-path")
    extra_group.add_argument("--mies-config-path")
    extra_group.add_argument("--rank-table-path")
    extra_group.add_argument("--weight-dir")

    dump_parser.set_defaults(func=dump_handler)

    return dump_parser
