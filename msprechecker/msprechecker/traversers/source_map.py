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
import json
from collections import deque

from .base import BaseTraverser


class SourceMappingTraverer(BaseTraverser):
    def __init__(self, lines, structure):
        self.lines = lines
        self.structure = structure
        self.key_map = {}
        super().__init__(json.loads('\n'.join(lines)) if lines else {})

    def _traverse_dict(self, node: dict, path: str, queue: deque):
        current_line = 0
        seen_line_idx = set()

        for k, v in node.items():
            new_path = k if not path else path + "." + k
            found = False
            
            for line_idx in range(current_line, len(self.lines)):
                cur = self.lines[line_idx]
                m = re.search(rf'\s*"{(re.escape(k))}"\s*:', cur)
                if m:
                    start_col = m.start(0) + len(m.group(0).split('"')[0])
                    self.key_map[new_path] = (line_idx, start_col, start_col + len(k))
                    if line_idx in seen_line_idx:
                        continue
                    seen_line_idx.add(line_idx)
                    found = True
                    break
                    
            if not found:
                raise ValueError(f"Key '{k}' not found in JSON")
                
            queue.append((v, new_path))
