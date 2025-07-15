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
import argparse
from textwrap import dedent

from msguard import Rule, where, Path

from ..checkers import (
    DefaultChecker,
    RankTableChecker, UserConfigChecker, MindIEEnvChecker, ModelConfigChecker,
    StressCollector
)
from ..reporters import ConfigReporter, DefaultReporter


def precheck_handler(args):
    args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
    check_rule = where(
        args.unsafe_mode,
        Path.exists() & Path.is_file(),
        Rule.input_file_read,
        description="run msprechecker in unsafe mode"
    )

    skip_default_checker = args.mindie_env_path or args.user_config_path

    config_errors = {}
    if check_rule.is_satisfied_by(args.rank_table_path):
        rank_table_checker = RankTableChecker(rank_table_path=args.rank_table_path)
        rank_table_errors = rank_table_checker.check()
        config_errors['rank_table'] = (rank_table_errors, rank_table_checker.traverser)

    if check_rule.is_satisfied_by(args.user_config_path):
        user_config_checker = UserConfigChecker(user_config_path=args.user_config_path)
        user_config_errors = user_config_checker.check()
        config_errors['user_config'] = (user_config_errors, user_config_checker.traverser)

    if check_rule.is_satisfied_by(args.mindie_env_path):
        mindie_env_checker = MindIEEnvChecker(mindie_env_path=args.mindie_env_path)
        mindie_env_errors = mindie_env_checker.check()
        config_errors['mindie_env'] = (mindie_env_errors, mindie_env_checker.traverser)
    
    if check_rule.is_satisfied_by(args.model_config_path):
        model_config_checker = ModelConfigChecker(model_config_path=args.model_config_path)
        model_config_errors = model_config_checker.check()
        config_errors['model_config'] = (model_config_errors, model_config_checker.traverser)
    
    if not skip_default_checker:
        default_errors = {}
        default_errors.update(DefaultChecker.check())
 
        if args.hardware:
            args.threshold /= 100
            default_errors.update(StressCollector(args.threshold).check())

        DefaultReporter().report(default_errors)

    if config_errors:
        ConfigReporter().report(config_errors)


def setup_precheck_parser(subparsers):
    precheck_parser = subparsers.add_parser(
        'precheck',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=dedent('''\
            PRECHECK - Run a seires of validations and checks for different PD deployment.

            Mix Mode (default):
              - Validate environment, system, and HCCL settings.
              - Generate 'msprechecker_env.sh' if environment issues found.

            Disaggregation Mode:
              - Validate only user_config.json and mindie_env.json.
              - Skip environment/system/HCCL checks.
        '''),
        usage='msprechecker precheck [OPTIONS]',
        epilog=dedent('''\
            Examples:
              msprechecker precheck --rank-table hccl_8s_64p.json --weight-dir ./Llama3-70B                   # Full validation (default)
              msprechecker precheck --user-config-path /config/user.json --mindie-env-path /env/mindie.json   # Disaggregation mode
              msprechecker precheck --save-env-path /tmp/repair_env.sh                                        # Custom repair script location
        '''),
        help="Run comprehensive system validation for different PD deployment scenarios"
    )

    env_group = precheck_parser.add_argument_group("Environment Options")
    env_group.add_argument(
        "--save-env-path",
        metavar="",
        default="./msprechecker_env.sh",
        help="Specify a custom file path for the generated environment repair script. Default: './msprechecker_env.sh'"
    )
    env_group.add_argument(
        "--filter",
        action="store_true",
        default=True,
        help="Filter and collect only Ascend-related environment variables. Default: True."
    )

    pd_disagg_group = precheck_parser.add_argument_group("PD Disaggregation Options")
    pd_disagg_group.add_argument(
        "--user-config-path",
        metavar="",
        help="Path to the 'user_config.json' file for Kubernetes-based deployments."
    )
    pd_disagg_group.add_argument(
        "--mindie-env-path",
        metavar="",
        help="Path to the 'mindie_env.json' file for Kubernetes-based deployments."
    )

    pd_mix_group = precheck_parser.add_argument_group("PD Mixed Mode Options")
    pd_mix_group.add_argument(
        "--mies-config-path",
        metavar="",
        help="Path to the 'config.json' file for daemon-based deployments."
    )

    network_group = precheck_parser.add_argument_group("Network Options")
    network_group.add_argument(
        "--rank-table-path",
        metavar="",
        help="Path to the rank table file. Supports both A2 and A3 formats."
    )

    model_group = precheck_parser.add_argument_group("Model Options")
    model_group.add_argument(
        "--weight-dir",
        metavar="",
        help="Directory path containing model weights."
    )
    model_group.add_argument(
        "--block-num",
        metavar="",
        help="Specify the number of blocks for model partitioning."
    )

    stress_test_group = precheck_parser.add_argument_group("Stress Test Options")
    stress_test_group.add_argument(
        "--hardware",
        action="store_true",
        default=False,
        help="Enable hardware stress testing. Default: False."
    )
    stress_test_group.add_argument(
        "--threshold",
        type=int,
        choices=range(0, 101),
        default=20,
        metavar="0-100",
        help="Set the failure threshold percentage (0-100). Default: 20."
    )

    custom_group = precheck_parser.add_argument_group("Custom Validation Options")
    custom_group.add_argument(
        "--custom-config-path",
        metavar="",
        help="Path to a custom validation rules configuration file."
    )
    custom_group.add_argument(
        "--severity-level",
        metavar="",
        default="low",
        help="Report only issues with the specified severity level or higher. Default: low."
    )
    custom_group.add_argument(
        "--unsafe-mode",
        action="store_true",
        help="disable seom security validations (NOT recommended for production use). Default: False"
    )
    precheck_parser.set_defaults(func=precheck_handler)

    return precheck_parser
