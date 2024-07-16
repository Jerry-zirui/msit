from functools import wraps

from typing import Any, Callable, Union, List


from components.utils.check.number_checker import NumberChecker
from components.utils.check.string_checker import StringChecker
from components.utils.check.dict_checker import DictChecker
from components.utils.check.checker import AndChecker


class NumConverter:
    def __init__(self, convert_type=float):
        self.convert_type = convert_type
        
    def convert(self, value: str):
        try:
            if self.convert_type == int:
                return int(value), True, ""
            elif self.convert_type == float:
                return float(value), True, ""
            else:
                return value, True, ""
        except ValueError as er:
            return value, False, str(er) 
    
    def __call__(self, value) -> Any:
        return self.convert(value)


class Rule:
    def num() -> NumberChecker:
        return NumberChecker().is_number()
    
    def str() -> StringChecker:
        return StringChecker().is_str()
    
    def dict() -> DictChecker:
        return DictChecker.is_dict()

    def to_int() -> NumberChecker:
        return NumberChecker(converter=NumConverter(int))

    def to_float() -> NumberChecker:
        return NumberChecker(converter=NumConverter(float))
    

print("Rule  =========== >")
print(Rule.to_float().is_within_range(1.2, 3.4).check(2.0))
print(Rule.to_float().is_within_range(1.2, 3.4).check("2"))
print(Rule.to_float().is_within_range(1.2, 3.4).check(5.0))
print(Rule.to_float().is_within_range(1.2, 3.4).check("5.2"))
print(Rule.to_int().is_within_range(1.2, 3.4).check("2"))
print(Rule.to_int().is_within_range(1.2, 3.4).check("5.2"))
print(Rule.to_float().is_within_range(1.2, 3.4).check("EE5.2"))