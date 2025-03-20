# Copyright Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import os
import shutil
import tempfile
from typing import Iterable

import torch
from safetensors.torch import save, load_file

from ascend_utils.common.security import SafeWriteUmask, get_valid_write_path, get_valid_read_path

TMP = 'tmp'


class OffloadedTensorListIter:
    def __init__(self, offloaded_tensor_list):
        self._offloaded_tensor_list = offloaded_tensor_list
        self._idx = 0
        self._len = len(offloaded_tensor_list)

    def __next__(self):
        if self._idx >= self._len:
            raise StopIteration

        result = self._offloaded_tensor_list[self._idx]
        self._idx += 1
        return result


class OffloadedTensorList(Iterable):
    def __init__(self, parent=None, prefix='tmp', is_reserved=False):
        if parent and not isinstance(parent, str):
            raise TypeError(f'parent must be str, not {type(parent).__name__}')

        if not isinstance(prefix, str):
            raise TypeError(f'prefix must be str, not {type(prefix).__name__}')

        super().__init__()

        self._prefix = prefix
        self._is_reserved = is_reserved
        self._parent = parent
        self._dir = None
        self._file_name_list = []

    def __del__(self):
        if not self._is_reserved:
            shutil.rmtree(self._dir)

    def __getitem__(self, idx):
        if not isinstance(idx, int):
            raise KeyError(str(idx))

        if idx < 0 or idx >= len(self):
            raise IndexError(f'index: {idx} out of range [0, {len(self) - 1}]')

        tmp_file_name = self._file_name_list[idx]
        tmp_file_path = os.path.join(self._dir, tmp_file_name)
        tmp_file_path = get_valid_read_path(tmp_file_path, extensions=['.safetensors'])
        return load_file(tmp_file_path)[TMP]

    def __iter__(self):
        return OffloadedTensorListIter(self)

    def __len__(self):
        return len(self._file_name_list)

    def __bool__(self):
        return bool(self._file_name_list)

    def append(self, *tensors):
        for tensor in tensors:
            self._append(tensor)

    def to_list(self):
        return list(self)

    def _append(self, tensor: torch.Tensor):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'tensor list only accept torch.Tensor, not {type(tensor).__name__}')

        if not self._dir:
            self._mkdir()

        with tempfile.NamedTemporaryFile(prefix=f'{self._prefix}_{len(self)}_',
                                         suffix='.safetensors',
                                         dir=self._dir,
                                         delete=False) as tmp_file:
            tmp_file.write(save({TMP: tensor}))
            self._file_name_list.append(tmp_file.name)

    def _mkdir(self):
        self._dir = tempfile.mkdtemp(prefix=f'{self._prefix}_', dir=self._parent)
        del self._parent
