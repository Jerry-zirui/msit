from functools import wraps
from typing import Callable, Union, List

from enum import Enum, unique


class CheckResult:
    def __init__(self, is_pass=True, msg="") -> None:
        self.is_pass = bool(is_pass)
        self.msg = msg

    def __bool__(self):
        return self.is_pass

    def __str__(self) -> str:
        if self.is_pass:
            return "pass"
        else:
            return self.msg

    def __repr__(self) -> str:
        return f"{self.is_pass}:{self.msg}"


class WaitingChecker:
    def __init__(self, func, checker: "Checker", args, kwargs, err_msg=None) -> None:
        self.func = func
        self.checker = checker
        self.args = args
        self.kwargs = kwargs
        self.err_msg = f"{self.name} check failed." if err_msg is None else err_msg

    @property
    def name(self):
        return self.func.__name__

    def check(self):
        is_pass = self.func(self.checker, *self.args, **self.kwargs)
        if isinstance(is_pass, CheckResult):
            return is_pass
        elif isinstance(is_pass, tuple) and len(is_pass) == 2:
            return CheckResult(is_pass[0], is_pass[1])
        else:
            return CheckResult(bool(is_pass), self.err_msg)


def rule(err_msg=None) -> Callable:
    def make_rule_wrapper(func: Callable) -> Callable:

        @wraps(func)
        def wrapper(checker: "Checker", *args, **kwargs) -> Union["Checker", CheckResult]:
            waiting_checker = WaitingChecker(func, checker, args, kwargs, err_msg)
            if checker.has_instance():
                convert_pass = checker.convert_instance()
                if not convert_pass:
                    return convert_pass
                return waiting_checker.check()

            checker.add_waiting_checker(waiting_checker)
            return checker

        return wrapper

    return make_rule_wrapper


@unique
class EnumInstance(Enum):
    NO_INSTANCE = 0


class Checker:
    def __init__(self, instance=EnumInstance.NO_INSTANCE, converter=None):
        self.instance = instance
        self.waiting_checkers: List[WaitingChecker] = []
        self.converter = converter

    def has_instance(self):
        return self.instance != EnumInstance.NO_INSTANCE

    def add_waiting_checker(self, waiting_checker: WaitingChecker):
        self.waiting_checkers.append(waiting_checker)
        
    def convert_instance(self):
        if self.converter is None:
            return CheckResult()
        
        self.instance, is_pass, err_msg = self.converter(self.instance)
        return CheckResult(is_pass, err_msg)

    def check(self, value, will_raise=False) -> CheckResult:
        self.instance = value
        is_pass = self.convert_instance()
        if is_pass:
            for waiting_checker in self.waiting_checkers:
                is_pass = waiting_checker.check()
                if not is_pass:
                    break

        if not is_pass and will_raise:
            raise ValueError(is_pass)
        return is_pass

    @rule(err_msg="value is None")
    def not_none(self) -> Union["Checker", CheckResult]:
        return self.instance is not None

    @rule()
    def not_eq(self, cmp_value)-> Union["Checker", CheckResult]:
        return self.instance != cmp_value, f"why is {cmp_value}?"

    @rule()
    def union_checker(self)-> Union["Checker", CheckResult]:
        return CheckResult(self.not_none() and self.not_eq(10), "is None or is 10")

    @rule(err_msg="too small")
    def more_then_100(self)-> Union["Checker", CheckResult]:
        is_pass = self.not_none() and self.not_eq(100)
        if not is_pass:
            return is_pass

        return self.instance > 100

    @rule(err_msg="too small")
    def more_then_1000(self) -> Union["Checker", CheckResult]:
        is_pass = self.not_none() and self.not_eq(100)
        if not is_pass:
            return is_pass

        return self.instance > 1000


class AndChecker:
    def __init__(self, *rules:Checker) -> None:
        self.rules: List[Checker] = list(rules)

    def check(self, value, will_raise=False) -> CheckResult:
        self.instance = value
        for rule in self.rules:
            is_pass = rule.check(value, will_raise)
            if not is_pass:
                return is_pass
        
        return CheckResult()


class OrChecker:
    def __init__(self, *rules:Checker) -> None:
        self.rules: List[Checker] = list(rules)

    def check(self, value, will_raise=False) -> CheckResult:
        self.instance = value
        is_pass = CheckResult()
        for rule in self.rules:
            is_pass = rule.check(value, will_raise)
            if is_pass:
                return is_pass
        
        return is_pass
    
###### 测试代码 ###

# 正常判断

print(Checker(10).not_eq(10))  # False
print(Checker(10).not_none())  # True
print(Checker(None).not_eq(10))  # True
print(Checker(None).not_none())  # False

# rule 判断
my_rule = Checker().not_none().not_eq(10)
print("======== rule 判断 =========")
print(my_rule.check(10))  # False
print(my_rule.check(None))  # False
print(my_rule.check(8))  # True

# rule 冲突修改

print("======== rule 冲突修改 =========")
my_rule = Checker().not_none().not_eq(10).not_eq(9).not_eq(8)

my_rule2 = Checker().union_checker()
my_rule3 = Checker().union_checker().not_eq(8)

print(my_rule.check(10))  # False
print(my_rule.check(8))  # False
print(my_rule2.check(10))  # False
print(my_rule2.check(8))  # True
# 没跑过
print(my_rule3.check(10))  # False
print(my_rule3.check(11))  # True

