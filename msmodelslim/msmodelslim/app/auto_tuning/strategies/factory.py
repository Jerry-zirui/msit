# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Type, Callable, Any

from msmodelslim.app.auto_tuning.strategies.base import BaseTuningStrategy

strategies: dict[str, Type[BaseTuningStrategy]] = {}


class Factory:
    @staticmethod
    def register(name: str) -> Callable[[Any], Type[BaseTuningStrategy]]:
        def decorator(cls) -> Type[BaseTuningStrategy]:
            if name in strategies:
                raise ValueError(f"Strategy {name} already registered")
            if not isinstance(cls, type) or not issubclass(cls, BaseTuningStrategy):
                raise ValueError(f"{cls.__name__} must inherit from {BaseTuningStrategy.__name__}")
            strategies[name] = cls
            return cls

        return decorator

    @staticmethod
    def create(name: str) -> Type[BaseTuningStrategy]:
        if name not in strategies:
            raise ValueError(f"Strategy {name} not found")
        return strategies[name]
