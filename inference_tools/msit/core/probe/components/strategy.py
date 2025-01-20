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

from msit.common.log import logger
from msit.common.exceptions import MsitException
from msit.common.constants import PathConst, DumpConst, MsgConst
from msit.core.probe.dump import OnnxModelLoader, OnnxModelActuator, OnnxModelDumper, OnnxModelConvertor, \
    OnnxModelWriter
from msit.core.probe.base import LoadStrategy, ActuateStrategy, DumpStrategy, ConvertStrategy, WriteStrategy
from msit.utils.toolkits import is_saved_model_scene


class FullLoadStrategy(LoadStrategy):
    @staticmethod
    def _load_onnx_model(cfg):
        loader = OnnxModelLoader(cfg)
        model, inputs_tensor_info = loader.get_model_and_input_tensor_info()
        input_map = loader.get_inputs_data(inputs_tensor_info)
        return model, input_map

    @staticmethod
    def _load_saved_model_for_cpu(cfg):
        pass

    @staticmethod
    def _load_saved_model_for_npu(cfg):
        pass

    @staticmethod
    def _load_om_model(cfg):
        pass

    @staticmethod
    def _load_pb_model(cfg):
        pass

    def load(self, cfg, *args, **kwargs):
        logger.info("Using full load strategy: loading entire model at once.")
        if cfg.device:
            logger.info(f"Deploy data dump task on the {cfg.device.upper()}.")
        else:
            raise MsitException(
                MsgConst.INVALID_ARGU, 
                '"device" or `--device (-d)` must be set to either "cpu" or "npu" when dumping the offline model.'
            )
        if cfg.device == DumpConst.CPU:
            if is_saved_model_scene(cfg.exec[0]):
                return self._load_saved_model_for_cpu(cfg)
            elif cfg.exec[0].endswith(PathConst.SUFFIX_ONNX):
                return self._load_onnx_model(cfg)
            elif cfg.exec[0].endswith(PathConst.SUFFIX_PB):
                return self._load_pb_model(cfg)
            else:
                pass
        elif cfg.device == DumpConst.NPU:
            if is_saved_model_scene(cfg.exec[0]):
                return self._load_saved_model_for_npu(cfg)
            elif cfg.exec[0].endswith(PathConst.SUFFIX_OM):
                return self._load_om_model(cfg)
            else:
                pass
        else:
            pass


class OfflineModelActuateStrategy(ActuateStrategy):
    @staticmethod
    def _actuate_onnx_model(cfg, model, input_map):
        actuator = OnnxModelActuator(cfg)
        new_model_path = actuator.export_new_model(model)
        output = actuator.run_model(new_model_path, input_map)
        return output

    def actuate(self, cfg, *args, **kwargs):
        if cfg.device == DumpConst.CPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_ONNX):
                return self._actuate_onnx_model(cfg, kwargs["model"], kwargs["input_map"])
            elif cfg.exec[0].endswith(PathConst.SUFFIX_PB):
                pass
            else:
                pass
        elif cfg.device == DumpConst.NPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_OM):
                pass
            else:
                pass
        else:
            pass


class OfflineModelDumpStrategy(DumpStrategy):
    def __init__(self):
        self.dumper = None

    def register_hook(self, cfg, *args, **kwargs):
        if cfg.device == DumpConst.CPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_ONNX):
                return self._onnx_model_hook(cfg)
            elif cfg.exec[0].endswith(PathConst.SUFFIX_PB):
                pass
            else:
                pass
        elif cfg.device == DumpConst.NPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_OM):
                pass
            else:
                pass
        else:
            raise MsitException(
                MsgConst.INVALID_ARGU, 
                '"device" or `--device (-d)` must be set to either "cpu" or "npu" when dumping the offline model.'
            )

    def capture_data(self):
        return self.dumper._capture_data()

    def release_hook(self):
        self.dumper.release()

    def dump(self, cfg, *args, **kwargs):
        if cfg.device == DumpConst.CPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_ONNX):
                return self._dump_onnx_model(kwargs["input_map"], kwargs["output"])
            elif cfg.exec[0].endswith(PathConst.SUFFIX_PB):
                pass
            else:
                pass
        elif cfg.device == DumpConst.NPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_OM):
                pass
            else:
                pass
        else:
            raise MsitException(
                MsgConst.INVALID_ARGU, 
                '"device" or `--device (-d)` must be set to either "cpu" or "npu" when dumping the offline model.'
            )

    def _onnx_model_hook(self, cfg):
        self.dumper = OnnxModelDumper(cfg)
        self.dumper.register_hook()

    def _dump_onnx_model(self, input_map, output_list):
        return self.dumper.get_input_output_map(input_map, output_list)


class OfflineModelConvertStrategy(ConvertStrategy):
    @staticmethod
    def _convert_onnx_model(cfg, input_map, output_map):
        convertor = OnnxModelConvertor(cfg)
        return convertor.convert_format((input_map, output_map))

    def convert(self, cfg, *args, **kwargs):
        if cfg.device == DumpConst.CPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_ONNX):
                return self._convert_onnx_model(cfg, kwargs["input_map"], kwargs["output_map"])
            elif cfg.exec[0].endswith(PathConst.SUFFIX_PB):
                pass
            else:
                pass
        elif cfg.device == DumpConst.NPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_OM):
                pass
            else:
                pass
        else:
            pass


class OfflineModelWriteStrategy(WriteStrategy):
    @staticmethod
    def _write_onnx_model(cfg, input_map, output_map, node_list):
        writer = OnnxModelWriter(cfg)
        writer.summ_dump_data(input_map, output_map, node_list)

    def write(self, cfg, *args, **kwargs):
        if cfg.device == DumpConst.CPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_ONNX):
                self._write_onnx_model(cfg, kwargs["input_map"], kwargs["output_map"], kwargs["node_list"])
            elif cfg.exec[0].endswith(PathConst.SUFFIX_PB):
                pass
            else:
                pass
        elif cfg.device == DumpConst.NPU:
            if is_saved_model_scene(cfg.exec[0]):
                pass
            elif cfg.exec[0].endswith(PathConst.SUFFIX_OM):
                pass
            else:
                pass
        else:
            pass
