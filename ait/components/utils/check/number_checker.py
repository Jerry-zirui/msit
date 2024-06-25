import math

from ait.ait.components.utils.check.checker import Checker, Rule


class NumberChecker(Checker):
    def __init__(self, num):
        super().__init__()
        self.num = num

    # 判断是否为数值
    def is_number(self):
        if isinstance(self.num, (int, float)):
            return True, ""
        else:
            return False, "Not number"

    # 判断是否为正数
    def is_positive(self):
        if self.num > 0:
            return True, ""
        else:
            return False, "Not Positive"

    # 判断是否为负数
    def is_negative(self):
        if self.num < 0:
            return True, ""
        else:
            return False, "Not Negative"

    # 判断是否为0
    def is_zero(self):
        if self.num == 0:
            return True, ""
        else:
            return False, "Not Zero"

    # 判断是否为偶数
    def is_even(self):
        if self.num % 2 == 0:
            return True, ""
        else:
            return False, "Not even"

    # 判断是否为奇数
    def is_odd(self):
        return not self.is_even()

    # 判断是否为质数
    def is_prime(self):
        if self.num <= 1:
            return False, "Not Prime"
        for i in range(2, int(self.num ** 0.5) + 1):
            if self.num % i == 0:
                return False, "Not Prime"
        return True, ""

    # 判断一个数能否被另一个数整除
    def is_divisible_by(self, target):
        if self.num % target == 0:
            return True, ""
        else:
            return False, "Not Divisible"

    # 判断一个数是否在指定的范围内
    def is_within_range(self, min_value, max_value):
        if min_value <= self.num <= max_value:
            return True, ""
        else:
            return False, "Not Within Range"

    # 判断一个数是否为完全平方数
    def is_perfect_square(self):
        if isinstance(math.sqrt(self.num), int):
            return True, ""
        else:
            return False, "Not Perfect Square"

    # 判断一个数是否为斐波那契数
    def is_fibonacci(self):
        a, b = 0, 1
        while a < self.num:
            a, b = b, a + b
        if a == self.num:
            return True, ""
        else:
            return False, "Not Fibonacci"


class NumberRule(Rule):
    def __init__(self):
        super().__init__()

    def number(self):
        self.is_number = True
        return self

    def positive(self):
        self.is_positive = True
        return self

    def negative(self):
        self.is_negative = True
        return self

    def zero(self):
        self.is_zero = True
        return self

    def even(self):
        self.is_even = True
        return self

    def odd(self):
        self.is_odd = True
        return self

    def prime(self):
        self.is_prime = True
        return self

    def divisible_by(self, target):
        self.is_divisible_by = True
        self.target = target
        return self

    def within_range(self, min_num, max_num):
        self.is_within_range = True
        self.min = min_num
        self.max = max_num
        return self

    def perfect_square(self):
        self.is_perfect_square = True
        return self

    def fibonacci(self):
        self.is_fibonacci = True
        return self

    def check(self, num):
        number_checker = NumberChecker(num)
        if self.is_number:
            self.res, self.msg = number_checker.is_number()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_positive:
            self.res, self.msg = number_checker.is_positive()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_negative:
            self.res, self.msg = number_checker.is_negative()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_zero:
            self.res, self.msg = number_checker.is_zero()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_even:
            self.res, self.msg = number_checker.is_even()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_odd:
            self.res, self.msg = number_checker.is_odd()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_prime:
            self.res, self.msg = number_checker.is_prime()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_divisible_by:
            self.res, self.msg = number_checker.is_divisible_by(self.target)
            if not self.res:
                raise ValueError(self.msg)
        if self.is_within_range:
            self.res, self.msg = number_checker.is_within_range(self.min, self.max)
            if not self.res:
                raise ValueError(self.msg)
        if self.is_perfect_square:
            self.res, self.msg = number_checker.is_perfect_square()
            if not self.res:
                raise ValueError(self.msg)
        if self.is_fibonacci:
            self.res, self.msg = number_checker.is_fibonacci()
            if not self.res:
                raise ValueError(self.msg)
        return self.res, self.msg

# def main():
#     print(NumberRule().number().check(20))
#
# if __name__ == "__main__":
#     main()
