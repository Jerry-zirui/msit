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

import re
import os
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed

from msguard.security import walk_s

from .base import BaseCollector


class WeightCollector(BaseCollector):
    def __init__(self, *, weight_dir=None, chunk_size=None):
        self.weight_dir = weight_dir
        self.chunk_size = chunk_size
        super().__init__()
    
    @staticmethod
    def _calculate_hash256(filepath, chunk_size):
        sha256_hash = hashlib.sha256()

        with open(filepath, 'rb') as f:
            while True:
                data = f.read(chunk_size)
                if not data:
                    break
                sha256_hash.update(data)
        
        return sha256_hash.hexdigest()

    def collect(self):
        results = {}

        if self.weight_dir is None or self.chunk_size is None:
            return results
        
        tensor_suffix = '.safetensors'
        tensor_files = [path for path in walk_s(self.weight_dir) if path.endswith(tensor_suffix)]

        if not tensor_files:
            error_context = self.create_error_context(__file__, 'collect', 52)
            self.add_error(
                error_context,
                "权重目录下没有找到符合条件的权重路径",
                reason=f"工具只会收集 {tensor_suffix!r} 结尾的权重路径，且符合安全要求。如需跳过安全校验，添加 '--unsafe-mode' 选项来运行工具"
            )
            return results

        max_workers = min(len(tensor_files), os.cpu_count())
        tensor_id_pattern = re.compile(rf'(\d+)-of-\d+{re.escape(tensor_suffix)}')

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._calculate_hash256, tensor_file, self.chunk_size): tensor_file
                for tensor_file in tensor_files
            }

            for future in as_completed(futures):
                tensor_file = futures[future]
                tensor_basename = os.path.basename(tensor_file)
                m = tensor_id_pattern.search(tensor_basename)
                tensor_id = m.group(1) if m else tensor_basename

                try:
                    result = future.result()
                except Exception as e:
                    error_context = self.create_error_context(__file__, 'collect', 60)
                    self.add_error(error_context, f"计算文件 sha256 哈希失败: {tensor_file}", reason=str(e))
                    result = "Unknown"
                results[tensor_id] = result
        
        return results
