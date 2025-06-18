# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from pathlib import Path

from transformers import PreTrainedTokenizerBase

from .default import DefaultModelAdapter
from .factory import ModelFactory
from ..base.const import DeviceType
from ...utils.safe_utils import SafeGenerator


@ModelFactory.register("Qwen1-14B")
class Qwen3ModelAdapter(DefaultModelAdapter):
    def __init__(self, model_name, ori_path: Path, device: DeviceType = DeviceType.NPU,
                 trust_remote_code: bool = False):
        super().__init__(model_name, ori_path, device, trust_remote_code)

    def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase:
        return SafeGenerator.get_tokenizer_from_pretrained(
            model_path=str(self.ori),
            use_fast=False,
            legacy=False,
            padding_side='left',
            pad_token='<|extra_0|>',
            eos_token='<|endoftext|>',
            trust_remote_code=trust_remote_code)
