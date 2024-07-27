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
    def is_value_valid(self, key, check_rule: Checker, default_value=None) -> Union["DictChecker", CheckResult]:
        return check_rule.check(self.instance.get(key, default_value))

    @rule()
    def is_values_valid(self, default_value=None, **value_rules: Checker) -> Union["DictChecker", CheckResult]:
        is_pass = self.is_dict()
        if not is_pass:
            return is_pass
        self.instance: dict
        err_msgs = []
        for key, value_rule in value_rules.items():
            value = self.instance.get(key, default_value)
            rule_is_pass = value_rule.check(value)
            if not rule_is_pass:
                is_pass = False
                err_msgs.append(f"{key} is invalid. {str(rule_is_pass)}")

        return is_pass, "\n".join(err_msgs)

    @rule()
    def is_key_type_valid(self, exp_type) -> Union["DictChecker", CheckResult]:
        is_valid = True
        err_msg = []
        for key in self.instance.keys():
            if not isinstance(key, exp_type):
                is_valid = False
                err_msg.append(f'The type of key is not {exp_type.__name__}')
        return is_valid, "\n".join(err_msg)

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
# aa = {"a": {"ab": 7}, "b": 2, "c": -3}
# bb = {}
# print(DictChecker(aa).is_key_exists_in_dict("d"))
# print(DictChecker().is_dict().is_dict_empty().check(bb))
# print(DictChecker(aa).is_value_valid(key="c", check_rule=DictChecker().is_dict().is_key_exists_in_dict("y")))
# print(DictChecker(aa).is_key_type_valid("b", int))
# print(DictChecker(aa).is_value_type_valid("a", dict))
