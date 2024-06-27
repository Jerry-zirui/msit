import math

import ait.ait.components.utils.check.checker
from ait.ait.components.utils.check.checker import Checker, CheckResult, WaitingChecker


class NumberChecker(Checker):
    def __init__(self, instance):
        super().__init__(instance)

    # 判断是否为数值
    @ait.ait.components.utils.check.checker.rule()
    def is_number(self):
        return CheckResult(isinstance(self.instance, (int, float)), "not number")

    # 判断是否为正数
    @ait.ait.components.utils.check.checker.rule()
    def is_positive(self):
        return CheckResult(self.instance > 0, "not positive")

    # 判断是否为负数
    @ait.ait.components.utils.check.checker.rule()
    def is_negative(self):
        return CheckResult(self.instance < 0, "not negative")

    # 判断是否为0
    @ait.ait.components.utils.check.checker.rule()
    def is_zero(self):
        return CheckResult(self.instance == 0, "not zero")

    # 判断是否为偶数
    @ait.ait.components.utils.check.checker.rule()
    def is_even(self):
        return CheckResult(self.instance % 2 == 0, "not even")

    # 判断是否为奇数
    @ait.ait.components.utils.check.checker.rule()
    def is_odd(self):
        return CheckResult(not self.is_even(), "not odd")

    # 判断是否为质数
    @ait.ait.components.utils.check.checker.rule()
    def is_prime(self):
        if self.instance <= 1:
            return CheckResult(False, "not prime")
        for i in range(2, int(self.instance ** 0.5) + 1):
            if self.instance % i == 0:
                return CheckResult(False, "not prime")
        return CheckResult(True, "")

    # 判断一个数能否被另一个数整除
    @ait.ait.components.utils.check.checker.rule()
    def is_divisible_by(self, target):
        return CheckResult(target % self.instance == 0, f"not divisible by {target}")

    # 判断一个数是否在指定的范围内
    @ait.ait.components.utils.check.checker.rule()
    def is_within_range(self, min_value, max_value):
        return CheckResult(min_value <= self.instance <= max_value, f"not between {min_value} and  {max_value}")

    # 判断一个数是否为完全平方数
    @ait.ait.components.utils.check.checker.rule()
    def is_perfect_square(self):
        if self.instance < 0:
            return CheckResult(False, "not perfect square")
        else:
            return CheckResult(math.sqrt(self.instance) == int(math.sqrt(self.instance)), "not perfect square")

    # 判断一个数是否为斐波那契数
    @ait.ait.components.utils.check.checker.rule()
    def is_fibonacci(self):
        a, b = 0, 1
        while a < self.instance:
            a, b = b, a + b
        return CheckResult(a == self.instance, "not fibonacci")


# if __name__ == "__main__":
#     print(NumberChecker("232").is_number())
#     print(NumberChecker(-2).is_positive())
#     print(NumberChecker(2).is_negative())
#     print(NumberChecker(1).is_zero())
#     print(NumberChecker(231).is_even())
#     print(NumberChecker(232).is_odd())
#     print(NumberChecker(4).is_prime())
#     print(NumberChecker(3).is_divisible_by(16))
#     print(NumberChecker(-16).is_perfect_square())
#     print(NumberChecker(7).is_fibonacci())
#     print(NumberChecker(7).is_within_range(4, 5))
