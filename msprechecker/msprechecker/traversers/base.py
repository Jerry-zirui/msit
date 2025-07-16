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


from abc import ABC, abstractmethod
from collections import deque


class BaseTraverser(ABC):
    def __init__(self, data):
        self.data = data
        self.visited_path = {}
        self._traverse()

    def _traverse(self):
        queue = deque()
        queue.append((self.data, ""))

        while queue:
            node, path = queue.popleft()

            if path:
                self.visited_path[path] = node

            if isinstance(node, dict):
                self._traverse_dict(node, path, queue)
            elif isinstance(node, list):
                self._traverse_list(node, path, queue)

    @abstractmethod
    def _traverse_dict(self, node: dict, path: str, queue: deque):
        pass

    def _traverse_list(self, node: list, path: str, queue: deque):
        for i, v in enumerate(node):
            new_path = f"[{i}]" if not path else path + f"[{i}]"
            queue.append((v, new_path))
