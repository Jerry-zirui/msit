from components.utils.check.checker import Checker, CheckResult, rule


class ArgsChecker(Checker):
    @rule()
    def is_args_type_valid(self, exp_type):
        return CheckResult(isinstance(self.instance, exp_type), f"The type of input is not {exp_type}")

# test
# print(ArgsChecker(5).is_args_type_valid(float))
