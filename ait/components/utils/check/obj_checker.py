from typing import Union
from components.utils.check.checker import Checker, CheckResult, rule


class ObjectChecker(Checker):
    @rule()
    def is_value_valid(self, key, check_rule: Checker, default_value=None) -> Union["ObjectChecker", CheckResult]:
        value = getattr(self.instance, key, default_value)
        print(value)
        return check_rule.check(value)
