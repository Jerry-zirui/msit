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

import json
import argparse

from msguard.security import open_s

from ..comparators import DefaultComparator, ConfigComparator
from ..reporters import FlatReporter, JsonReporter


def load_dumped_files(file_paths):
    path_to_default_data = {}
    path_to_conf_data = {}

    for path in file_paths:
        with open_s(path) as f:
            json_data = json.load(f)
            conf_data = {}
            if 'conf' in json_data:
                conf_data = json_data.pop('conf')
            path_to_default_data[path] = json_data
            path_to_conf_data[path] = conf_data

    return path_to_default_data, path_to_conf_data


def compare_handler(args):
    if len(args.dumped_path) < 2:
        raise argparse.ArgumentError(args.dumped_path, "You need two or more files to compare")

    path_to_default_data, path_to_conf_data = load_dumped_files(args.dumped_path)
    default_diff = DefaultComparator().compare(path_to_default_data)
    config_diff = ConfigComparator().compare(path_to_conf_data)
    FlatReporter().report(default_diff)
    JsonReporter().report(config_diff)


def setup_compare_parser(subparsers):
    compare_parser = subparsers.add_parser("compare", help="Compare")
    compare_parser.add_argument("dumped_path", nargs="+")

    compare_parser.set_defaults(func=compare_handler)

    return compare_parser
