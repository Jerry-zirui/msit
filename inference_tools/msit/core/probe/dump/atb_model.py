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

from msit.utils.env import evars
from msit.utils.log import logger
from msit.utils.toolkits import run_subprocess
from msit.utils.constants import DumpConst
from msit.common.dirs import DirPool
from msit.common.ascend import cann_tools


class AtbModelConfiguration:
    def __init__(self, task, dump_path, dump_extra, dump_time, op_id, op_name):
        self.task = task
        self.dump_path = dump_path
        self.dump_extra = dump_extra or []
        self.dump_time = dump_time or "3"
        self.op_id = op_id or []
        self.op_name = op_name or ""

    @property
    def is_use_cxx11(self):
        lib_atb_path = cann_tools.get_lib_atb_path()
        output = run_subprocess(["nm", "-D", lib_atb_path], check_interval=0, capture_output=True)
        abi_result = [line for line in (output or "").splitlines() if "Probe" in line and "cxx11" in line]
        return len(abi_result) > 0

    def set_env_vars(self):
        self._set_dump_path()
        self._set_dump_extra()
        self._set_dump_time()
        self._set_op_id()
        self._set_op_name()
          
        

    def _set_dump_path(self):
        evars.set(DumpConst.ENVVAR_MSIT_OUTPUT_DIR, DirPool.get_msit_dir())

    def _set_dump_extra(self):
        if "desc" in self.dump_extra:
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR, "2")
            self.dump_extra.remove("desc")
        else:
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR, "1")
        if "onnx" in self.dump_extra:
            if "model" not in self.dump_extra:
                self.dump_extra.append("model")
            logger.info("The dumped model will be converted to an ONNX model.")
            


    def _set_dump_time(self):
        if self.dump_time == "3":
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_IN_BEFORE_OUT_AFTER, "1")
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_TIME, "1")
        else:
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_IN_BEFORE_OUT_AFTER, "0")
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_TIME, self.dump_time)

    def _set_op_id(self):
        if self.op_id:
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_IDS, ",".join([str(i) for i in self.op_id]))
        else:
            evars.delete(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_IDS)

    def _set_op_name(self):
        if self.op_name:
            evars.set(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_RUNNER, str(self.op_name).lower())
        else:
            evars.delete(DumpConst.ENVVAR_MSIT_SAVE_TENSOR_RUNNER)
