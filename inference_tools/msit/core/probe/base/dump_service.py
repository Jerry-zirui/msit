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

from tqdm import tqdm

from msit.common.dirs import DirPool
from msit.common.validation import InputJson
from msit.core.probe.config_initiator import DumpConfig
from msit.base import Component, ServiceProbe, Dict2Class
from msit.utils.log import print_log_with_star
from msit.utils.exceptions import MsitException
from msit.utils.constants import PathConst, MsgConst, DumpConst, CompConst
from msit.utils.toolkits import get_name_and_ext, is_file, is_saved_model_scene


class ServiceDump(ServiceProbe):
    def __init__(self, config_path="", task="", step=None, dump_path="", args=None):
        super().__init__()
        if config_path or dump_path:
            self.is_from_cmd = False
            config = DumpConfig(config_path).check_config(task, step, dump_path)
        elif args:
            self.is_from_cmd = True
            config = DumpConfig(config_path).check_config(args=args)
        else:
            raise MsitException(
                MsgConst.REQUIRED_ARGU_MISSING, \
                "When using msit's Python interface for data dump, 'config_path' or 'dump_path' must be set."
            )
        self.cfg = Dict2Class(config)
        self._init_param()

    @property
    def is_offline_model(self):
        if len(self.cfg.exec) == 1:
            if is_file(self.cfg.exec[0]) and get_name_and_ext(self.cfg.exec[0])[1] in PathConst.SUFFIX_OFFLINE_MODEL:
                return True
            elif is_saved_model_scene(self.cfg.exec[0]):
                return True
            else:
                return False
        return False

    def construct(self):
        if self.is_offline_model:
            if self.cfg.device == DumpConst.CPU:
                if is_saved_model_scene(self.cfg.exec[0]):
                    pass
                elif self.cfg.exec[0].endswith(PathConst.SUFFIX_ONNX):
                    self._construct_for_onnx_model()
                elif self.cfg.exec[0].endswith(PathConst.SUFFIX_PB):
                    pass
                else:
                    pass
            elif self.cfg.device == DumpConst.NPU:
                if is_saved_model_scene(self.cfg.exec[0]):
                    self._construct_for_saved_model_on_npu()
                elif self.cfg.exec[0].endswith(PathConst.SUFFIX_OM):
                    pass
                else:
                    pass
            else:
                raise MsitException(
                    MsgConst.INVALID_ARGU, 
                    '"device" or `--device (-d)` must be set to either "cpu" or "npu" when dumping the offline model.'
                )
        else:
            pass

    def _run(self):
        print_log_with_star(f"The currently executing dump task is {self.cfg.task}.")
        if self.is_offline_model:
            if len(self.cfg.input_shape) > 1:
                for inshape in tqdm(self.cfg.input_shape, desc="Processing"):
                    self.cfg.input_shape = inshape
                    self.start()
                    self.step()
            else:
                self.start()
        else:
            pass
        print_log_with_star("msit completed successfully.")

    def _init_param(self):
        DirPool.make_msit_dir(self.cfg.dump_path)
        if self.is_offline_model:
            shape, path = InputJson(self.cfg.input_json).parse()
            setattr(self.cfg, "input_shape", shape)
            setattr(self.cfg, "input_path", path)
        else:
            pass

    def _construct_for_onnx_model(self):
        self.actuator = Component.get(CompConst.ONNX_ACTUATOR_COMP)(priority=20, model_path=self.cfg.exec[0], 
                                                                    input_shape=self.cfg.input_shape, 
                                                                    input_path=self.cfg.input_path, 
                                                                    onnx_fusion_switch=self.cfg.onnx_fusion_switch)
        self.dumper = Component.get(CompConst.ONNX_DUMPER_COMP)(priority=10)
        self.writer = Component.get(CompConst.ONNX_WRITER_COMP)(priority=15, 
                                                                task=self.cfg.task, 
                                                                dump_mode=self.cfg.dump_mode)
        self.writer.subscribe(self.dumper)
