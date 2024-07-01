import components
from components.utils.check.checker import Checker, CheckResult


class DictChecker(Checker):

    @components.utils.check.checker.rule()
    def is_dict(self):
        return CheckResult(isinstance(self.instance, dict), f"Input object is not a dict.")

    @components.utils.check.checker.rule()
    def is_dict_empty(self):
        return CheckResult(bool(self.instance), f"Dict is empty.")

    @components.utils.check.checker.rule()
    def check_key_in_dict(self, key):
        res = self._find_key_in_dict(self.instance, key)
        return CheckResult(res, f"Key='{key}' is not in the dict.")

    @components.utils.check.checker.rule()
    def check_value_validate(self, key, rule):
        return rule.check(self.instance[key])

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
# print(DictChecker(aa).check_key_in_dict("d"))
# print(DictChecker().is_dict().is_dict_empty().check(bb))
# print(DictChecker(aa).check_value_validate(key="c", rule=DictChecker().is_dict().check_key_in_dict("y")))