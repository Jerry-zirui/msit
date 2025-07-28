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
import argparse
from textwrap import dedent

from msguard.security import open_s

from .legacy import add_legacy_argument, show_legacy_warnings
from ..utils import global_logger


def dump_handler(args):
    from ..collectors import (
        EnvCollector, SysCollector, ConfigCollector,
        AscendCollector, HCCLCollector, PingCollector,
        WeightCollector
    )

    show_legacy_warnings(args)
    # Prepare config paths
    args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
    if args.chunk_size:
        args.chunk_size *= args.chunk_size * 1024
    elif args.weight_dir:
        global_logger.warning("Skipping sha256sum of model tensors because '--chunk-size' is not specified.")

    # Define collectors
    config_collectors = {
        'user_config': args.user_config_path,
        'mindie_env': args.mindie_env_path,
        'mies_config': args.mies_config_path,
        'model_config': args.model_config_path,
        'rank_table': args.rank_table_path
    }
    main_collectors = {
        'env': EnvCollector(args.filter),
        'sys': SysCollector(),
        'ascend': AscendCollector(),
        'hccl': HCCLCollector(),
        'network': PingCollector(args.rank_table_path),
        'model_weight': WeightCollector(weight_dir=args.weight_dir, chunk_size=args.chunk_size)
    }

    dump_info = {}
    # Collect main info
    for key, collector in main_collectors.items():
        res = collector.collect()
        if getattr(collector, "errors", []):
            for error in collector.errors:
                global_logger.warning("Error occured at '%s': %s\n%s", error.context, error.what, error.reason)
        dump_info[key] = res

    # Collect config info
    dump_info['conf'] = {}
    for config_type, config_path in config_collectors.items():
        collector = ConfigCollector(config_path)
        res = collector.collect()
        if getattr(collector, "errors", []):
            for error in collector.errors:
                global_logger.warning("Error occured at '%s': %s\n%s", error.context, error.what, error.reason)
        dump_info['conf'][config_type] = res

    # Save to file
    with open_s(args.output_path, "w") as f:
        json.dump(dump_info, f, indent=4)
        
        global_logger.info("All information has been saved in: %r. You can use '--output-path' to specify the save location.", args.output_path)
        global_logger.info("What's Next?\n\tYou may now use 'msprechecker compare' to compare two or more dumped files for discrepancies")


def setup_dump_parser(subparsers):
    dump_parser = subparsers.add_parser(
        "dump",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=dedent('''\
            DUMP - Collect and save the current environment, system, and configuration context.

            This command gathers environment variables, system information, configuration files,
            and network topology, then saves them to a specified output file for later comparison.
        '''),
        usage='msprechecker dump [EXTRA OPTIONS] [--output-path <PATH>]',
        epilog=dedent('''\
            Example:
              msprechecker dump                                                                           # Default saved to current dir 'msprechecker_dumped.json'
              msprechecker dump --output-path /output/path                                                # Save snapshots to custom path: '/output/path'
              msprechecker dump --user-config-path user_config.json --mindie-env-path mindie_env.json     # Dump extra PD disaggregation configuration files
        '''),
        help="Dump the current context for later comparison",
    )

    add_legacy_argument(dump_parser, True)

    dump_parser.add_argument(
        "--output-path",
        metavar="",
        default="./msprechecker_dumped.json",
        help="Path to save the dumped context (JSON format) Default: './msprechecker_dumped.json'."
    )

    extra_group = dump_parser.add_argument_group("Extra Options")
    extra_group.add_argument(
        "--filter",
        action="store_true",
        default=True,
        help="Filter and collect only Ascend-related environment variables. Default: True."
    )
    extra_group.add_argument(
        "--user-config-path",
        metavar="",
        help="Path to the 'user_config.json' file for Kubernetes-based deployments."
    )
    extra_group.add_argument(
        "--mindie-env-path",
        metavar="",
        help="Path to the 'mindie_env.json' file for Kubernetes-based deployments."
    )
    extra_group.add_argument(
        "--mies-config-path",
        metavar="",
        help="Path to the 'config.json' file for daemon-based deployments."
    )
    extra_group.add_argument(
        "--rank-table-path",
        metavar="",
        help="Path to the rank table file. Supports both A2 and A3 formats."
    )
    extra_group.add_argument(
        "--weight-dir",
        metavar="",
        help="Directory path containing model weights."
    )
    extra_group.add_argument(
        "--chunk-size",
        metavar="",
        choices=[32, 64, 128, 256],
        type=int,
        help="Specify the chunk size (in MB) for calculating sha256sum of model tensors. Only tensors will be checksummed if this option is set. Supported values: 32, 64, 128, 256."
    )

    dump_parser.set_defaults(func=dump_handler)

    return dump_parser
