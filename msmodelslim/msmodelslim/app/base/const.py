# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from enum import Enum


class ExtendedEnum(Enum):
    @classmethod
    def values(cls):
        return list(map(lambda c: c.value, cls))

    @classmethod
    def names(cls):
        return list(map(lambda c: c.name, cls))


class EvaluationDatasetType(ExtendedEnum):
    BOOLQ = "boolq"
    CEVAL = "ceval"


class DeviceType(ExtendedEnum):
    NPU = "npu"
    CPU = "cpu"


class QuantType(ExtendedEnum):
    W4A16 = "w4a16"
    W4A8 = "w4a8"
    W4A4 = "w4a4"
    W8A16 = "w8a16"
    W8A8 = "w8a8"
    W8A8_DYNAMIC = "w8a8_dynamic"
    W8A8S = "w8a8s"
    W8A8C8 = "w8a8c8"
