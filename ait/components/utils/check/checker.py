from functools import wraps
from typing import Callable, Union, Tuple, List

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
    def __init__(self, func, checker: "Checker", args, kwargs) -> None:
        self.func = func
        self.checker: "Checker" = checker
        self.args = args
        self.kwargs = kwargs

    @property
    def name(self):
        return self.func.__name__

    def check(self):
        if self.checker.is_checked(self.func.__name__):
            return CheckResult(True, "")
        else:
            self.checker.add_checked_name(self.func.__name__)
        return self.func(self.checker, *self.args, **self.kwargs)


def rule():
    def make_rule_wrapper(func: Callable):

        @wraps(func)
        def wrapper(checker: "Checker", *args, **kwargs):
            waiting_checker = WaitingChecker(func, checker, args, kwargs)
            if checker.has_instance():
                return waiting_checker.check()

            checker.add_waiting_checker(waiting_checker)
            return checker

        return wrapper

    return make_rule_wrapper


@unique
class EnumInstance(Enum):
    NO_INSTANCE = 0


class Checker:
    def __init__(self, instance=EnumInstance.NO_INSTANCE):
        self.instance = instance
        self.checking = False
        self.waiting_checkers: List[WaitingChecker] = []
        self.checked_names = set()

    def has_instance(self):
        return self.instance != EnumInstance.NO_INSTANCE

    def add_waiting_checker(self, waiting_checker: WaitingChecker):

        self.waiting_checkers.append(waiting_checker)

    def is_checked(self, name):
        # 同样函数不调用两遍
        if self.checking:
            return name in self.checked_names
        else:
            return False

    def add_checked_name(self, name):
        if self.checking:
            self.checked_names.add(name)

    def check(self, value):
        self.instance = value
        self.checking = True
        self.checked_names = set()  # 同样的rule不重复执行
        res = CheckResult()
        for waiting_checker in reversed(self.waiting_checkers):
            res = waiting_checker.check()
            if not res:
                break

        self.checking = False
        return res

    @rule()
    def not_none(self) -> Union["Checker", Tuple[bool, str]]:
        return CheckResult(self.instance is not None, "value is None")

    @rule()
    def not_eq(self, cmp_value):
        return CheckResult(self.instance != cmp_value, f"why is {cmp_value}?")

    @rule()
    def union_checker(self):
        return CheckResult(self.not_none() and self.not_eq(10), "is None or is 10")


###### 测试代码 ###

# 正常判断

# print(Checker(10).not_eq(10))  # False
# print(Checker(10).not_none())  # True
# print(Checker(None).not_eq(10))  # True
# print(Checker(None).not_none())  # False
#
# # rule 判断
# my_rule = Checker().not_none().not_eq(10)
# print("======== rule 判断 =========")
# print(my_rule.check(10))  # False
# print(my_rule.check(None))  # False
# print(my_rule.check(8))  # True
#
# # rule 冲突修改
#
# print("======== rule 冲突修改 =========")
# my_rule = Checker().not_none().not_eq(10).not_eq(9).not_eq(8)
#
# my_rule2 = Checker().union_checker()
# my_rule3 = Checker().union_checker().not_eq(8)
#
# print(my_rule.check(10))  # True
# print(my_rule.check(8))  # False
# print(my_rule2.check(10))  # False
# print(my_rule2.check(8))  # True
# # 没跑过
# print(my_rule3.check(10))  # True
# print(my_rule3.check(8))  # False
