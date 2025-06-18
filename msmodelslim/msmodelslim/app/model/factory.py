# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Type

from .base import BaseModelAdapter

model_map = {}


class ModelFactory:
    @staticmethod
    def register(model_name: str):
        def decorator(cls) -> Type[BaseModelAdapter]:
            if model_name in model_map:
                raise ValueError(f"Model {model_name} already registered")
            if isinstance(cls, type) and issubclass(cls, BaseModelAdapter):
                model_map[model_name] = cls
            else:
                raise ValueError(f"Class {cls.__name__} is not a subclass of ModelAdapterInterface")
            return cls

        return decorator

    @staticmethod
    def create(model_name: str) -> Type[BaseModelAdapter]:
        if model_name not in model_map:
            if 'default' in model_map:
                model_name = 'default'
            else:
                raise ValueError(f"Model {model_name} not found")
        return model_map[model_name]
