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

from .base import BaseComparator


class DefaultComparator(BaseComparator):
    @staticmethod
    def compare(path_to_data):
        # file_section_data: {file_path: {section: {key: value}}}
        # Goal: For each section, for each key, collect values from all files and report differences
        if not path_to_data:
            return {}

        # Collect all sections and keys across all files
        section_keys = {}
        for sections in path_to_data.values():
            for section, key_values in sections.items():
                if section not in section_keys:
                    section_keys[section] = set()
                section_keys[section].update(key_values.keys())

        # For each section and key, collect values from all files
        result = {}
        for section, keys in section_keys.items():
            file_sections = {
                file_path: path_to_data[file_path].get(section, {})
                for file_path in path_to_data
            }
            section_diff = {}
            for key in sorted(keys):
                values = {
                    file_path: file_sections[file_path].get(key, BaseComparator.MISSING_VALUE)
                    for file_path in path_to_data
                }
                if not DefaultComparator.all_values_equal(values, path_to_data):
                    section_diff[key] = values

            result[section] = section_diff

        return result
