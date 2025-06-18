# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase, PreTrainedModel

from msmodelslim.utils.safe_utils import SafeGenerator
from .add_safetensors import add_safetensors
from .convert_fp8_to_bf16 import auto_convert_model_fp8_to_bf16, OpsType
from ..default import DefaultModelAdapter
from ..factory import ModelFactory
from ...base.const import DeviceType


@ModelFactory.register("DeepSeek-v2")
class DeepSeekModelAdapter(DefaultModelAdapter):
    def __init__(self, model_name, ori_path: Path, device: DeviceType = DeviceType.NPU,
                 trust_remote_code: bool = False):
        super().__init__(model_name, ori_path, device, trust_remote_code)

    def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase:
        return SafeGenerator.get_tokenizer_from_pretrained(
            model_path=str(self.ori),
            use_fast=False,
            legacy=False,
            add_eos_token=True,
            trust_remote_code=trust_remote_code)

    def _load_model(self, device: DeviceType = DeviceType.NPU, trust_remote_code: bool = False) -> PreTrainedModel:
        device_map = 'cpu' if device is DeviceType.CPU else 'auto'
        dtype = self.config.torch_dtype if device is DeviceType.NPU else torch.float32

        return SafeGenerator.get_model_from_pretrained(
            model_path=str(self.ori),
            device_map=device_map,
            torch_dtype='auto',
            low_cpu_mem_usage=True,
            attn_implementation='eager',
            trust_remote_code=trust_remote_code)

    def _get_model_type(self) -> str:
        return "DeepSeek"

    def _load_hook(self) -> None:
        auto_convert_model_fp8_to_bf16(self.model, str(self.ori), OpsType.AUTO)

    def _persist_hook(self) -> None:
        add_safetensors(org_paths=str(self.ori), target_dir=str(self.path), safetensors_prefix="mtp_float",
                        max_file_size_gb=5, prefix="model.layers.61.")
