from typing import Union
from components.utils.check.checker import Checker, CheckResult, rule


class ListChecker(Checker):

    @rule
    def is_list(self) -> Union["ListChecker", CheckResult]:
        return isinstance(self.instance, list), "Input object is not a list."

    @rule
    def is_list_empty(self) -> Union["ListChecker", CheckResult]:
        return bool(self.instance), "List is empty."

    @rule
    def is_element_type_valid(self, exp_type) -> Union["ListChecker", CheckResult]:
        is_valid = all(isinstance(element, exp_type) for element in self.instance)
        return is_valid, f"Not all elements are of type {exp_type.__name__}"

    @rule
    def is_length_valid(self, min_length, max_length) -> Union["ListChecker", CheckResult]:
        length = len(self.instance)
        length_valid = True
        err_msg = []
        if min_length is not None and length < min_length:
            length_valid = False
            err_msg.append(f"List is shorter than the minimum length of {min_length}.")
        if max_length is not None and length > max_length:
            length_valid = False
            err_msg.append(f"List is longer than the maximum length of {max_length}.")
        return length_valid, "\n".join(err_msg)


## test
# aa = [1, 2, 3]
# bb = 1
# ListChecker(bb).is_list()
