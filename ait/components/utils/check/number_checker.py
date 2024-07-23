from typing import Union
import components
from components.utils.check.checker import Checker, CheckResult, rule


class NumberChecker(Checker):
    # def __init__(self):
    #     super().__init__()

    # 判断是否为数值
    @rule()
    def is_number(self) -> Union["NumberChecker", CheckResult]:
        return CheckResult(isinstance(self.instance, (int, float)), "not number")

    # 判断是否为整数
    @rule()
    def is_int(self) -> Union["NumberChecker", CheckResult]:
        return CheckResult(isinstance(self.instance, int), "not integer")

    # 判断是否为浮点数
    @rule()
    def is_float(self) -> Union["NumberChecker", CheckResult]:
        return CheckResult(isinstance(self.instance, float), "not float")

    # 判断是否为0
    @rule()
    def is_zero(self) -> Union["NumberChecker", CheckResult]:
        return CheckResult(self.instance == 0, "not zero")

    # 判断一个数能否被另一个数整除
    @rule()
    def is_divisible_by(self, target) -> Union["NumberChecker", CheckResult]:
        return CheckResult(target % self.instance == 0, f"not divisible by {target}")

    # 判断一个数是否在指定的范围内
    @rule()
    def in_range(self, min_value, max_value) -> Union["NumberChecker", CheckResult]:
        return self.min(min_value) and self.max(max_value)

    @rule()
    def min(self, min_value) -> Union["NumberChecker", CheckResult]:
        return CheckResult(min_value <= self.instance, f"less then {min_value}")

    @rule()
    def max(self, max_value) -> Union["NumberChecker", CheckResult]:
        return CheckResult(self.instance <= max_value, f"more then {max_value}")
    
    @rule()
    def less_then(self, max_value) -> Union["NumberChecker", CheckResult]:
        return CheckResult(max_value > self.instance, f"not less then {max_value}")

    @rule()
    def more_then(self, min_value) -> Union["NumberChecker", CheckResult]:
        return CheckResult(self.instance > min_value, f"not more then {min_value}")


if __name__ == "__main__":
    print(NumberChecker("232").is_number())
    # print(NumberChecker(2.2).is_int())
    # print(NumberChecker(2).is_float())
    # print(NumberChecker(1).is_zero())
    # print(NumberChecker(3).is_divisible_by(16))
    # print(NumberChecker(7).in_range(4, 5))
    print(NumberChecker().is_number().is_zero().check(10))
