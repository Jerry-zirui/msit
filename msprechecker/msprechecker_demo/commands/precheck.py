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

from ..utils import Config
from ..collectors import EnvCollector, SysCollector, ConfigCollector, AscendCollector, NetWorkCollector, HCCLCollector
from ..checkers import DefaultChecker, RankTableChecker
from ..reporters import FlatReporter, ConfigReporter

from msguard import Rule


def precheck_handler(args):
    args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
    config = Config(
        args.user_config_path,
        args.mindie_env_path,
        args.mies_config_path,
        args.model_config_path,
        args.rank_table_path
    )

    default_errors = DefaultChecker().check()
    config_errors = {}
    if Rule.input_file_read.is_satisfied_by(config.rank_table):
        rank_table_errors = RankTableChecker(config=config).check()
        config_errors['rank_table'] = rank_table_errors
    
    print(default_errors)
    print(config_errors)
    
    # if Rule.input_file_read.is_satisfied_by(config.user_config):
    #     user_config_errors = UserConfigChecker().check()
    #     config_errors.update(user_config_errors)
    
    # if Rule.input_file_read.is_satisfied_by(config.mindie_env):
    #     user_config_errors = MindIEEnvChecker().check()
    #     config_errors.update(user_config_errors)
    
    # if Rule.input_file_read.is_satisfied_by(config.mies_config):
    #     user_config_errors = MiesConfigChecker().check()
    #     config_errors.update(user_config_errors)
    
    # if Rule.input_file_read.is_satisfied_by(config.model_config_path):
    #     user_config_errors = ModelConfigChecker().check()
    #     config_errors.update(user_config_errors)

    # DefaultReporter().report(default_errors)
    # ConfigReporter().report(config_errors)

# def precheck_handler(args):
#     args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
#     config = Config(
#         args.user_config_path,
#         args.mindie_env_path,
#         args.mies_config_path,
#         args.model_config_path,
#         args.rank_table_path
#     )

#     dump_info = {}
#     dump_info['env'] = EnvCollector().collect()
#     dump_info['sys'] = SysCollector().collect()
#     dump_info['conf'] = ConfigCollector(config, raw=True).collect()
#     dump_info['ascend'] = AscendCollector().collect()

#     errors = {}
#     errors['env'] = FlatChecker(dump_info, 'env').check()
#     errors['sys'] = FlatChecker(dump_info, 'sys').check()
#     errors['ascend'] = FlatChecker(dump_info, 'ascend').check()
#     tree_checker = TreeChecker(dump_info['conf'])
#     errors['conf'] = tree_checker.check()

#     FlatReporter().report_check(errors, 'env')
#     FlatReporter().report_check(errors, 'sys')
#     FlatReporter().report_check(errors, 'ascend')
#     ConfigReporter(tree_checker).report()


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

    custom_group = precheck_parser.add_argument_group("Custom Options")
    custom_group.add_argument("--custom-config-path")
    custom_group.add_argument("--severity-level", default="low", help="Report only issues of a given severity level or higher.")
    custom_group.add_argument("--cc", "--compute-capability", action='store_true')
    
    precheck_parser.set_defaults(func=precheck_handler)

    return precheck_parser
