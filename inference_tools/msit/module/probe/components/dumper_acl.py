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

from msit.base import BaseComponent, Component, ProducerComp
from msit.common.dirs import DirPool
from msit.module.probe.dump.acl_manager import acl_device_manager
from msit.utils.constants import CompConst, MsgConst, PathConst
from msit.utils.exceptions import MsitException
from msit.utils.io import save_json
from msit.utils.log import logger
from msit.utils.path import get_abs_path, join_path


class ACLDumpDataProcessor:
    def __init__(self, chunk, dump_file_path):
        self.dump_chunk = chunk
        self.buffer_bytes = bytes()
        self.total_len = 0
        self.dump_file_path = dump_file_path
        self.completed = False

    @property
    def is_completed(self):
        return self.completed

    def get_data(self):
        if not self.buffer_bytes or not self.completed:
            return None

        return self.buffer_bytes

    def process_data(self):
        if self.completed:
            logger.error(f"DataProcessor receive data when completed. Some errors may occur.")
            return

        if self.dump_chunk["is_last_chunk"]:
            self.completed = True

        buf_len = self.dump_chunk["buf_len"]
        if buf_len == 0 or buf_len + self.total_len > PathConst.SIZE_4G:
            raise MsitException(
                MsgConst.PARSING_FAILED,
                f"Buffer overflow(cached size {self.total_len}),\
                                receiving size:{buf_len}.",
            )

        self.total_len += buf_len
        self.buffer_bytes += self.dump_chunk["data_buf"]


@Component.register(CompConst.ACL_DUMPER_COMP)
class ACLDumperComp(ProducerComp):
    def __init__(self, priority, data_mode, model_path, device_id):
        super().__init__(priority)
        self.data_processor_map = {}
        self.data_map = {}
        self.data_mode = data_mode
        self.model_path = model_path
        self.acl_resource_manager = acl_device_manager.get_acl_resource_manager(device_id)

    def activate(self, *args, **kwargs):
        self.acl_resource_manager.initialize()
        self.acl_resource_manager.set_dump(self._get_dump_json(), self._dump_call_back)

    def deactivate(self, *args, **kwargs):
        self.acl_resource_manager.destroy_resource()

    def load_data(self):
        if (not self.data_map) or (self.data_processor_map):
            return None
        
        data_map = self.data_map
        self.data_map = {}
        return data_map

    def _get_dump_json(self):
        model_name = self.model_path.split("/")[-1]
        acl_dump_json_dict = {
            "dump": {
                "dump_path": DirPool.get_msit_dir(),
                "dump_mode": self.data_mode[0],
                "dump_list": [{"model_name": model_name[: model_name.rfind(".")]}],
            }
        }

        acl_dump_json_path = join_path(DirPool.get_msit_dir(), "acl_dump.json")
        save_json(acl_dump_json_dict, acl_dump_json_path, indent=4)
        return acl_dump_json_path

    def _dump_call_back(self, chunk, length):
        dump_file_path = get_abs_path(chunk["file_name"])
        if dump_file_path not in self.data_processor_map:
            self.data_processor_map[dump_file_path] = ACLDumpDataProcessor(chunk, dump_file_path)
        processor = self.data_processor_map[dump_file_path]
        processor.process_data()

        if not processor.is_completed:
            return

        bytes_data = processor.get_data()
        if not bytes_data:
            return
        # Store the data in a Map to prevent processing errors caused by the model having 
        # already been finalized when directly publishing the last chunk of data.
        self.data_map[dump_file_path] = bytes_data
        self.data_processor_map.pop(dump_file_path)
