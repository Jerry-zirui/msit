from typing import Any
from components.utils.check.checker import Checker


class ArgsChecker:
    """
    parser.add_argument(..., type=ArgsChecker(Rule.to_int()), ...)
    """

    def __init__(self, rule: Checker) -> None:
        self.rule = rule

    def __call__(self, value) -> Any:
        self.rule.check(value, will_raise=True)
        return self.rule.get_value()
