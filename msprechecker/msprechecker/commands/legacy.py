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

import argparse
import warnings


def add_legacy_argument(parser: argparse.ArgumentParser, dump_mode=False):
    legacy_group = parser.add_argument_group(
        "Legacy Arguments (Deprecated)",
        "These arguments are maintained for backward compatibility and may be removed in future versions."
    )

    legacy_group.add_argument(
        "--log_level",
        choices=["info", "warning", "error", "debug"],
        help="Specify log level (legacy parameter)"
    )
    legacy_group.add_argument(
        "-ch", "--checkers",
        nargs="+",
        choices=["basic", "hccl", "model", "hardware", "all"],
        help="Specify checker types (legacy parameter)"
    )
    legacy_group.add_argument(
        "-service", "--service_config_path",
        help="MINDIE service or config json path (legacy parameter)"
    )
    legacy_group.add_argument(
        "-user", "--user_config_path",
        help="k8s user config json path (legacy parameter)"
    )
    legacy_group.add_argument(
        "--mindie_env_config_path",
        help="k8s mindie env config json path (legacy parameter)"
    )
    legacy_group.add_argument(
        "-ranktable", "--ranktable_file",
        help="HCCL rank table file path (legacy parameter)"
    )
    legacy_group.add_argument(
        "--weight_dir",
        help="Specify the model weight directory for model checks (legacy parameter)"
    )
    legacy_group.add_argument(
        "-blocknum", "--sha256_blocknum",
        type=int,
        help="Sampling file block number for checking sha256sum (legacy parameter)"
    )
    legacy_group.add_argument(
        "-add", "--additional_checks_yaml",
        help="additional checks replacing default checking values (legacy parameter)"
    )
    legacy_group.add_argument(
        "-s", "--save_env",
        help="Save env changes as a file (legacy parameter)"
    )

    if dump_mode:
        legacy_group.add_argument(
            "-d", "--dump_file_path",
            help="Path for saving envs (legacy parameter)"
        )


def show_legacy_warnings(args: argparse.Namespace):
    warnings.simplefilter('always', DeprecationWarning)

    if getattr(args, "log_level", None):
        warnings.warn(
            "The '--log_level' argument is deprecated. Please use '--severity-level' instead.",
            DeprecationWarning,
            stacklevel=3
        )
    if getattr(args, "checkers", None):
        warnings.warn(
            "The '--checkers' argument is deprecated. HCCL will be checked whenever '--rank-table-path' is given, "
            "model is triggered by '--weight-dir', and hardware is triggered by '--hardware'. "
            "This API is maintained for backward compatibility.",
            DeprecationWarning,
            stacklevel=3
        )
    if getattr(args, "service_config_path", None):
        warnings.warn(
            "The '--service_config_path' argument is deprecated. Please use '--mies-config-path' instead.",
            DeprecationWarning,
            stacklevel=3
        )
        args.mies_config_path = args.service_config_path
    if getattr(args, "mindie_env_config_path", None):
        warnings.warn(
            "The '--mindie_env_config_path' argument is deprecated. Please use '--mindie-env-path' instead.",
            DeprecationWarning,
            stacklevel=3
        )
        args.mindie_env_config_path = args.mies_config_path
    if getattr(args, "ranktable_file", None):
        warnings.warn(
            "The '--ranktable_file' argument is deprecated. Please use '--rank-table-path' instead.",
            DeprecationWarning,
            stacklevel=3
        )
        args.ranktable_file = args.rank_table_path
    if getattr(args, "sha256_blocknum", None):
        warnings.warn(
            "The '--sha256_blocknum' argument is deprecated. It is now migrated to 'msprechecker dump' option and "
            "use '--chunk-size' instead. No check will be applied. This API is maintained for backward compatibility.",
            DeprecationWarning,
            stacklevel=3
        )
        args.chunk_size = args.sha256_blocknum
    if getattr(args, "additional_checks_yaml", None):
        warnings.warn(
            "The '--additional_checks_yaml' argument is deprecated. Please use '--custom-config-path' instead.",
            DeprecationWarning,
            stacklevel=3
        )
        args.custom_config_path = args.additional_checks_yaml
    if getattr(args, "save_env", None):
        warnings.warn(
            "The '--save_env' argument is deprecated. Environment changes file will be stored under current working directory.",
            DeprecationWarning,
            stacklevel=3
        )
    if getattr(args, "dump_file_path", None):
        warnings.warn(
            "The '--dump_file_path' argument is deprecated. Please use '--output-path' instead.",
            DeprecationWarning,
            stacklevel=3
        )
        args.output_path = args.dump_file_path
