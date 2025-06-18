# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod
from typing import Callable
from pathlib import Path
from transformers import PreTrainedTokenizerBase, PreTrainedModel, PretrainedConfig

from msmodelslim.app.base.const import DeviceType


class BaseModelAdapter(ABC):
    def __init__(self, model_name: str, ori_path: Path, device: DeviceType=DeviceType.NPU, trust_remote_code=False):
        self._model_name = model_name
        self._ori_path = ori_path
        self._device = device
        self._path = None

        self._model_type = self._get_model_type()
        self._config = self._load_config()
        self._tokenizer = self._load_tokenizer(trust_remote_code=trust_remote_code)
        self._model = self._load_model(device=device, trust_remote_code=trust_remote_code)
        self._load_hook()

    @property
    def ori(self) -> Path:
        return self._ori_path

    @property
    def path(self) -> Path:
        if self._path is None:
            raise ValueError("Model is not persisted")
        return self._path

    @property
    def device(self) -> DeviceType:
        return self._device

    @property
    def config(self) -> PretrainedConfig:
        return self._config

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self._tokenizer

    @property
    def model(self) -> PreTrainedModel:
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_type(self) -> str:
        return self._model_type

    @abstractmethod
    def _get_model_type(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def _load_config(self) -> PretrainedConfig:
        raise NotImplementedError

    @abstractmethod
    def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase:
        raise NotImplementedError

    @abstractmethod
    def _load_model(self, device: DeviceType=DeviceType.NPU, trust_remote_code: bool=False) -> PreTrainedModel:
        raise NotImplementedError

    @abstractmethod
    def _load_hook(self) -> None:
        pass

    @abstractmethod
    def _persist_hook(self) -> None:
        pass

    def persist(self, save_path: Path, save_hook: Callable[[PreTrainedModel, Path], None]) -> None:
        self._path = save_path
        save_hook(self._model, save_path)
        self._persist_hook()

    def is_persisted(self) -> bool:
        return self._path is not None

    def release(self):
        self._model = None
        if self.device is DeviceType.NPU:
            import torch_npu
            torch_npu.npu.empty_cache()
