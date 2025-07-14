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

from msguard import Rule

from ..checkers import (
    DefaultChecker,
    RankTableChecker, UserConfigChecker, MindIEEnvChecker, ModelConfigChecker,
    StressCollector
)
from ..reporters import ConfigReporter, DefaultReporter


def precheck_handler(args):
    args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""

    skip_default_checker = args.mindie_env_path or args.user_config_path

    config_errors = {}
    if Rule.input_file_read.is_satisfied_by(args.rank_table_path):
        rank_table_checker = RankTableChecker(rank_table_path=args.rank_table_path)
        rank_table_errors = rank_table_checker.check()
        config_errors['rank_table'] = (rank_table_errors, rank_table_checker.traverser)

    if Rule.input_file_read.is_satisfied_by(args.user_config_path):
        user_config_checker = UserConfigChecker(user_config_path=args.user_config_path)
        user_config_errors = user_config_checker.check()
        config_errors['user_config'] = (user_config_errors, user_config_checker.traverser)

    if Rule.input_file_read.is_satisfied_by(args.mindie_env_path):
        mindie_env_checker = MindIEEnvChecker(mindie_env_path=args.mindie_env_path)
        mindie_env_errors = mindie_env_checker.check()
        config_errors['mindie_env'] = (mindie_env_errors, mindie_env_checker.traverser)
    
    if Rule.input_file_read.is_satisfied_by(args.model_config_path):
        model_config_checker = ModelConfigChecker(model_config_path=args.model_config_path)
        model_config_errors = model_config_checker.check()
        config_errors['model_config'] = (model_config_errors, model_config_checker.traverser)
    
    if not skip_default_checker:
        default_errors = {}
        default_errors.update(DefaultChecker.check())
 
        if args.hardware:
            default_errors.update(StressCollector(args.threshold).check())

        DefaultReporter().report(default_errors)

    if config_errors:
        ConfigReporter().report(config_errors)


def setup_precheck_parser(subparsers):
    cmd_name = "precheck"
    precheck_parser = subparsers.add_parser(
        cmd_name,
        usage=f"msprechecker {cmd_name} OPTIONS...",
        description="Dump the current context for later comparison",
        epilog="Example: "
        f"msprechecker {cmd_name} --user-config-path user_config.json"
        " --mindie-env-path mindie_env.json"
        " --rank-table hccl_2s_16p.json"
        " --weight-dir ./DeepSeek --output-path out.json",
        help="Run comprehensive precheck validations",
    )

    env_group = precheck_parser.add_argument_group("Env Options")
    env_group.add_argument("--save-env-path")
    env_group.add_argument("--filter", action="store_true")

    pd_disagg_group = precheck_parser.add_argument_group("PD Disaggregation Options")
    pd_disagg_group.add_argument("--user-config-path")
    pd_disagg_group.add_argument("--mindie-env-path")

    pd_mix_group = precheck_parser.add_argument_group("PD Mix Options")
    pd_mix_group.add_argument("--mies-config-path")

    network_group = precheck_parser.add_argument_group("Network Options")
    network_group.add_argument("--rank-table-path")

    model_group = precheck_parser.add_argument_group("Model Options")
    model_group.add_argument("--weight-dir")
    model_group.add_argument("--block-num")

    stress_test_group = precheck_parser.add_argument_group("Stress Test Options")
    stress_test_group.add_argument("--hardware", action="store_true", default=False)
    stress_test_group.add_argument("--threshold", type=float, default=0.2)

    custom_group = precheck_parser.add_argument_group("Custom Options")
    custom_group.add_argument("--custom-config-path")
    custom_group.add_argument("--severity-level", default="low", help="Report only issues of a given severity level or higher.")
    
    precheck_parser.set_defaults(func=precheck_handler)

    return precheck_parser
