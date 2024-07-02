from components.utils.check.checker import Checker, CheckResult
from components.utils.check.dict_checker import DictChecker
from components.utils.check.number_checker import NumberChecker


class ArgsChecker(Checker):
    pass


def validate_params(rule):
    def decorator(func):
        def wrapper(*args, **kwargs):
            if kwargs is not None:
                for key, value in kwargs.items():
                    if key in rule:
                        print(f"Check result: '{key}'=>{rule[key].check(value)}")
            if args is not None:
                for key, arg in zip(rule.keys(), args):
                    print(f"Check result: '{key}'=>{rule[key].check(arg)}")
            return func(*args, **kwargs)

        return wrapper

    return decorator


# test
# args传参时只能顺序校验，不能识别key校验，应该怎么解决？

# @validate_params({"a": NumberChecker().is_int(), "b": DictChecker().check_key_in_dict("c")})
# @validate_params({"b": DictChecker().check_key_in_dict("c")})
# def new_func(a: int, b: dict):
#     return f"{a} is {b}"


# print(new_func(a=3, b={"a": 8}))
# print(new_func(3, {"a": 8}))
