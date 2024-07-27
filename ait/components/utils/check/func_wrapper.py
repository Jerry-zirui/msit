from components.utils.check.checker import Checker, CheckResult, rule
from components.utils.check.dict_checker import DictChecker
from components.utils.check.number_checker import NumberChecker
import inspect
from typing import Callable, Dict
from functools import wraps


class FuncWrapper:
    def __init__(self, check_rules: Dict[str, Checker]) -> None:
        self.check_rules: Dict[str, Checker] = check_rules
        self.args_names = []
        self.args_name_set = set()
        self.var_keyword_rule = None

    def is_function_param_valid(self, to_raise, *args, **kwargs) -> bool:
        if kwargs is not None:
            for args_name, arg_value in kwargs.items():
                rule = self.check_rules.get(args_name)
                if rule is None and args_name not in self.args_name_set and self.var_keyword_rule is not None:
                    rule = self.var_keyword_rule
                if rule is None:
                    continue
                    
                is_pass = rule.check(arg_value, will_raise=to_raise)
                if not is_pass:
                    return bool(is_pass), f"{args_name} is invalid. {str(is_pass)}"

        if args is not None and len(self.args_names) > 0:
            for index, arg_value in enumerate(args):

                if len(self.args_names) > index:
                    args_name = self.args_names[index]
                else:
                    args_name = self.args_names[-1]

                rule = self.check_rules.get(args_name)
                if rule is None:
                    continue

                is_pass = rule.check(arg_value, will_raise=to_raise)
                if not is_pass:
                    return bool(is_pass), f"{args_name} is invalid. {str(is_pass)}"
        return True

    def parse_function(self, func):
        parameters = inspect.signature(func).parameters
        
        for param in parameters.values():
            if param.kind == inspect._ParameterKind.VAR_KEYWORD:
                self.var_keyword_rule = self.check_rules.get(param.name)
            else:
                self.args_names.append(param.name)
                if param.kind in [inspect._ParameterKind.POSITIONAL_OR_KEYWORD, inspect._ParameterKind.KEYWORD_ONLY]:
                    self.args_name_set.add(param.name)

    def create_warpper(self, ret_value, to_raise) -> Callable:
        def decorator(func) -> Callable:
            self.parse_function(func)
            @wraps(func)
            def wrapper(*args, **kwargs):
                is_pass = self.is_function_param_valid(to_raise, *args, **kwargs)
                if not is_pass:
                    # debug 打印
                    return ret_value
                else:
                    return func(*args, **kwargs)

            return wrapper

        return decorator

    def to_return(self, ret_value) -> Callable:
        return self.create_warpper(ret_value, False)

    def to_raise(self) -> Callable:
        return self.create_warpper(None, True)


def validate_params(check_rules) -> FuncWrapper:
    return FuncWrapper(check_rules)


# test
# args传参时只能顺序校验，不能识别key校验，应该怎么解决？


# print("##################")
# # @validate_params({"a": NumberChecker().is_int(), "b": DictChecker().is_key_exists_in_dict("c")})
# @validate_params({"b": DictChecker().is_value_valid("a", NumberChecker().is_int())}).to_return(False)
# def new_func(a: int, b: dict, *args, **kwargs):
#     return f"{a} is {b}"

# print(new_func(a=3, b={"a": "99"}))
# print(new_func(3, b={"a": 8}))


# print("##################2")
# @validate_params({"args": NumberChecker().is_int()}).to_return(False)
# def new_func2(a: int, b: dict, *args, **kwargs):
#     return f"{a} is {b}"

# print(new_func2(3, {"a": 8}, 4, 5, 6, 7))
# print(new_func2(3, {"a": 8}, 4, 5, 6, 7, "8T8"))



# print("##################3")
# @validate_params({"a": NumberChecker().is_int(), "b": DictChecker().is_dict()}).to_return(False)
# def new_func3(a: int, b: dict, *args, **kwargs):
#     return f"{a} is {b}"

# print(new_func3(3, {"a": 8}, 4, 5, 6, 7))
# print(new_func3("55", {"a": 8}, 4, 5, 6, 7, "8T8"))
# print(new_func3(3, ["a", 8], 4, 5, 6, 7, "8T8"))



# print("##################4")
# @validate_params({"a": NumberChecker().is_int(), "b": DictChecker().is_dict()}).to_raise()
# def new_func4(a: int, b: dict, *args, **kwargs):
#     return f"{a} is {b}"

# try:
#     print(new_func4(3, {"a": 8}, 4, 5, 6, 7))
#     print(new_func4("55", {"a": 8}, 4, 5, 6, 7, "8T8"))
#     print(new_func4(3, ["a", 8], 4, 5, 6, 7, "8T8"))
# except ValueError as ex:
#     print("raise:", ex) 
    
    

# print("##################5")
# @validate_params({"a": NumberChecker().is_int(), "kwargs": NumberChecker().is_int()}).to_return(False)
# def new_func5(a: int, b: dict, *args, **kwargs):
#     return f"{a} is {b}"

# print(new_func5(3, {"a": 8}, 4, g=5, f=6, h=7))
# print(new_func5(55, {"a": 8}, 4, 5, 6, g=7, f="8T8"))
# print(new_func5(3, b=4, f=7))
# print(new_func5(3, b=4, f='345'))
# print(new_func5(3, b="2345", f=345))

