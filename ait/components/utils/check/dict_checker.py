from typing import Union
from components.utils.check.checker import Checker, CheckResult, rule


class DictChecker(Checker):

    @rule()
    def is_dict(self) -> Union["DictChecker", CheckResult]:
        return CheckResult(isinstance(self.instance, dict), "Input object is not a dict.")

    @rule()
    def is_dict_empty(self) -> Union["DictChecker", CheckResult]:
        return CheckResult(bool(self.instance), "Dict is empty.")

    @rule()
    def is_key_exists_in_dict(self, key) -> Union["DictChecker", CheckResult]:
        res = self._find_key_in_dict(self.instance, key)
        return CheckResult(res, f"Key='{key}' is not in the dict.")

    @rule()
    def is_value_valid(self, key, check_rule:Checker) -> Union["DictChecker", CheckResult]:
        return check_rule.check(self.instance[key])

    @rule()
    def is_key_type_valid(self, key, exp_type) -> Union["DictChecker", CheckResult]:
        return CheckResult(isinstance(key, exp_type), f'The type of key is not {exp_type}')

    @rule()
    def is_value_type_valid(self, key, exp_type) -> Union["DictChecker", CheckResult]:
        return CheckResult(isinstance(self.instance[key], exp_type), f'The type of value is not {exp_type}')

    def _find_key_in_dict(self, my_dict, my_key):
        if isinstance(my_dict, dict):
            if my_key in my_dict.keys():
                return True
            else:
                for dict_val in my_dict.values():
                    if isinstance(dict_val, dict):
                        if self._find_key_in_dict(dict_val, my_key):
                            return True
            return False


# test
aa = {"a": {"ab": 7}, "b": 2, "c": -3}
# bb = {}
# print(DictChecker(aa).is_key_exists_in_dict("d"))
# print(DictChecker().is_dict().is_dict_empty().check(bb))
# print(DictChecker(aa).is_value_valid(key="c", check_rule=DictChecker().is_dict().is_key_exists_in_dict("y")))
print(DictChecker(aa).is_key_type_valid("b", int))
print(DictChecker(aa).is_value_type_valid("a", dict))
