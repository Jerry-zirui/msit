from functools import wraps

from typing import Callable, Union, List

from ait.components.utils.check.checker import EnumInstance

from .number_checker import NumberChecker
from .string_checker import StringChecker
from .dict_checker import DictChecker
from .checker import AndChecker


class StrNumberChecker(NumberChecker):
    def __init__(self, instance=EnumInstance.NO_INSTANCE, convert_type=None):
        self.convert_type = convert_type
        super().__init__(self.convert(instance))
        self.is_number()
        
    def convert(self, value: str):
        if not StringChecker(value).is_str():
            return value
        try:
            if self.convert_type == int or (self.convert_type == None and value.isdigit()):
                return int(value)
            elif self.convert_type == float or self.convert_type == None:
                return float(value)
            else:
                return value
        except ValueError as ignore:
            return value
    
    def check(self, value : str, will_raise=False):
        return super().check(self.convert(value), will_raise)


class Rule:
    def num() -> NumberChecker:
        return NumberChecker().is_number()
    
    def str() -> StringChecker:
        return StringChecker().is_str()
    
    def dict() -> DictChecker:
        return DictChecker.is_dict()
    
    def str_num() -> NumberChecker:
        return StrNumberChecker()

    def str_int() -> NumberChecker:
        return StrNumberChecker(convert_type=int)

    def str_float() -> NumberChecker:
        return StrNumberChecker(convert_type=float)
    
    