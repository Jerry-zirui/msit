from components.utils.check.checker import Checker, CheckResult, rule
from components.utils.check.dict_checker import DictChecker
from components.utils.check.number_checker import NumberChecker


def validate_params(check_rule):
    def decorator(func):
        def wrapper(*args, **kwargs):
            if kwargs is not None:
                for key, value in kwargs.items():
                    if key in check_rule:
                        print(f"Check result: '{key}'=>{check_rule[key].check(value)}")
            if args is not None:
                for key, arg in zip(check_rule.keys(), args):
                    print(f"Check result: '{key}'=>{check_rule[key].check(arg)}")
            return func(*args, **kwargs)

        return wrapper

    return decorator


# test
# args传参时只能顺序校验，不能识别key校验，应该怎么解决？

# @validate_params({"a": NumberChecker().is_int(), "b": DictChecker().is_key_exists_in_dict("c")})
# @validate_params(check_rule={"b": DictChecker().is_key_exists_in_dict("c")})
# def new_func(a: int, b: dict):
#     return f"{a} is {b}"


# new_func(a=3, b={"a": 8})
# new_func(3, b={"a": 8})
