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

from tqdm import tqdm

from msit.utils.toolkits import get_name_and_ext
from msit.base.component.manager import Scheduler, Component
from msit.common.dirs import DirPool
from msit.common.exceptions import MsitException
from msit.common.log import logger, print_log_with_star
from msit.common.constants import DumpConst, PathConst, CompConst, MsgConst


class Service:
    def __init__(self, args):
        self.args = args

    @staticmethod
    def _is_saved_model_scene(exec: list):
        saved_model_pb = os.path.join(exec[0], DumpConst.SAVED_MODEL_PB)
        if not os.path.isfile(saved_model_pb):
            return False
        variables_dir = os.path.join(exec[0], DumpConst.VARIABLES)
        return os.path.isdir(variables_dir)

    def run(self):
        print_log_with_star(f"The currently executing dump task is {self.args.task}.")
        if len(self.args.exec) == 2:
            pass
        elif len(self.args.exec) == 1:
            logger.info("Start offline model data dump...")
            if self.args.device == DumpConst.CPU:
                self._on_cpu()
            elif self.args.device == DumpConst.NPU:
                self._on_npu()
            else:
                raise MsitException(
                    MsgConst.INVALID_ARGU, 
                    '`--device (-d)` must be set to either "cpu" or "npu" when dumping the offline model.'
                )
        print_log_with_star("msit probe dump completed successfully.")

    def _rivet_offline_model(self, read_comp, execute_comp, writer_comp):
        def __one_step_infer():
            DirPool.make_dump_dir(self.args.dump_path, self.args.input_shape)
            reader = Component.get(read_comp)(self.args)
            execute = Component.get(execute_comp)(self.args)
            writer = Component.get(writer_comp)(self.args)
            execute.subscribe(reader)
            writer.subscribe(execute)
            scheduler = Scheduler()
            scheduler.add([reader, execute, writer])
        if self.args.dym_shape_range:
            min_len = min(len(value) for value in self.args.dym_shape_range.values())
            for i in tqdm(range(min_len), desc="Dump data based on multiple input shapes"):
                self.args.input_shape = {}
                for key in self.args.dym_shape_range:
                    self.args.input_shape[key] = self.args.dym_shape_range[key][i]
                __one_step_infer()
        else:
            __one_step_infer()

    def _on_cpu(self):
        logger.info("Deploy data dump task on the CPU.")
        if self._is_saved_model_scene(self.args.exec):
            return self._rivet_offline_model(CompConst.SAVEDMODELCPUREADER, CompConst.SAVEDMODELCPUACTUATOR, \
                                             CompConst.SAVEDMODELCPUWRITER)
        elif get_name_and_ext(self.args.exec[0])[1] == PathConst.SUFFIX_PB:
            return None
        elif get_name_and_ext(self.args.exec[0])[1] == PathConst.SUFFIX_ONNX:
            return self._rivet_offline_model(CompConst.ONNXREADER, CompConst.ONNXACTUATOR, CompConst.ONNXWRITER)
        else:
            return None

    def _on_npu(self):
        logger.info("Deploy data dump task on the NPU.")
        if self._is_saved_model_scene(self.args.exec):
            return self._rivet_offline_model(CompConst.SAVEDMODELNPUREADER, CompConst.SAVEDMODELNPUACTUATOR, \
                                             CompConst.SAVEDMODELNPUWRITER)
        elif get_name_and_ext(self.args.exec[0])[1] == PathConst.SUFFIX_OM:
            return None
        else:
            return None
