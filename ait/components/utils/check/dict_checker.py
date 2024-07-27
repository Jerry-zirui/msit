from typing import Union
from components.utils.check.checker import Checker, CheckResult, rule


class DictChecker(Checker):

    @rule()
    def is_dict(self) -> Union["DictChecker", CheckResult]:
        return isinstance(self.instance, dict), "Input object is not a dict."

    @rule()
    def is_dict_empty(self) -> Union["DictChecker", CheckResult]:
        is_pass = self.is_dict()
        if not is_pass:
            return is_pass
        return bool(self.instance), "Dict is empty."

    @rule()
    def is_key_exists_in_dict(self, key) -> Union["DictChecker", CheckResult]:
        is_pass = self.is_dict()
        if not is_pass:
            return is_pass
        res = self._find_key_in_dict(self.instance, key)
        return res, f"Key='{key}' is not in the dict."

    @rule()
    def is_values_valid(self, default_value=None, **value_rules: Checker) -> Union["DictChecker", CheckResult]:
        is_pass = self.is_dict()
        if not is_pass:
            return is_pass
        self.instance: dict
        err_msgs = []
        print(value_rules.items())
        for key, value_rule in value_rules.items():
            print(key, value_rule)
            value = self.instance.get(key, default_value)
            rule_is_pass = value_rule.check(value)
            if not rule_is_pass:
                is_pass = False
                err_msgs.append(f"{key} is invalid. {str(rule_is_pass)}")

        return is_pass, "\n".join(err_msgs)

    @rule()
    def is_key_type_valid(self, exp_type) -> Union["DictChecker", CheckResult]:
        is_pass = self.is_dict()
        if not is_pass:
            return is_pass
        err_msg = []
        for key in self.instance.keys():
            if not isinstance(key, exp_type):
                is_pass = False
                err_msg.append(f'The type of {key} is not {exp_type.__name__}')
        return is_pass, "\n".join(err_msg)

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


# aa = {"a": {"b": 1}}
# print(DictChecker(aa).is_values_valid(value_rules=DictChecker().is_dict()))
