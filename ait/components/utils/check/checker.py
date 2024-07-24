from functools import wraps
from typing import Callable, Union, List

from enum import Enum, unique


@unique
class EnumInstance(Enum):
    NO_INSTANCE = 0


class CheckResult:
    def __init__(self, is_pass=True, msg="") -> None:
        self.is_pass = bool(is_pass)
        self.msg = msg

    def get_msg(self):
        if self.is_pass:
            return "pass"
        else:
            return self.msg

    def __bool__(self):
        return self.is_pass

    def __str__(self) -> str:
        return self.get_msg()

    def __repr__(self) -> str:
        return f"{self.is_pass}:{self.msg}"


class WaitingRule:
    def __init__(self, func, args, kwargs, err_msg=None) -> None:
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self.err_msg = f"{self.name} check failed." if err_msg is None else err_msg

    @property
    def name(self):
        return self.func.__name__

    def check(self, instence: "CheckerInstence"):
        is_pass = self.func(instence, *self.args, **self.kwargs)
        if isinstance(is_pass, CheckResult):
            return is_pass
        elif isinstance(is_pass, tuple) and len(is_pass) == 2:
            return CheckResult(is_pass[0], is_pass[1])
        else:
            return CheckResult(bool(is_pass), self.err_msg)


class Recorder:
    def __init__(self) -> None:
        self.record_set = set()

    def add_record(self, *names) -> None:
        self.record_set.update(names)

    def in_records(self, name) -> bool:
        return name in self.record_set

    def union(self, recorder: "Recorder"):
        self.record_set.update(recorder.record_set)


class RuleRunner:
    def __init__(self) -> None:
        self.waiting_rules: List[WaitingRule] = []
        self.default_rules: List[WaitingRule] = []
        self.running_default = False
        self.instence = None
        self.recorder = Recorder()

    def add_rule(self, rule):
        self.waiting_rules.append(rule)

    def set_recorder(self, recorder: Recorder):
        self.recorder = recorder

    def get_recorder(self) -> Recorder:
        return self.recorder

    def run_rule(self, rule: WaitingRule):
        if self.running_default and self.recorder.in_records(rule.name):
            return CheckResult()
        self.recorder.add_record(rule.name)
        return rule.check(self.instence)

    def implement_check(self, instence: "CheckerInstence"):
        self.instence = instence
        self.running_default = False

        for rule in self.waiting_rules:
            is_pass = self.run_rule(rule)
            if not is_pass:
                return is_pass

        self.running_default = True
        for rule in self.default_rules:
            is_pass = self.run_rule(rule)
            if not is_pass:
                return is_pass
        return CheckResult()

    def is_running(self):
        return self.instence is not None

    def as_default(self):
        self.default_rules = self.waiting_rules
        self.waiting_rules = []
        return self


class CheckerInstence:
    def __init__(self, instance=EnumInstance.NO_INSTANCE, converter=None):
        self.instance = instance
        self.converter = converter

    def has_instance(self):
        return self.instance != EnumInstance.NO_INSTANCE

    def get_instance(self):
        return self.instance

    def get_value(self):
        # for args type
        return self.instance

    def convert_instance(self):
        if self.converter is None:
            return CheckResult()

        self.instance, is_pass, err_msg = self.converter(self.instance)
        return CheckResult(is_pass, err_msg)


def rule(err_msg=None) -> Callable:
    def make_rule_wrapper(func: Callable) -> Callable:

        @wraps(func)
        def wrapper(checker: "Checker", *args, **kwargs) -> Union["Checker", CheckResult]:
            waiting_rule = WaitingRule(func, args, kwargs, err_msg)
            if checker.is_running():
                return checker.run_rule(waiting_rule)
            else:
                checker.add_rule(waiting_rule)

            if checker.has_instance():
                return checker.check(checker.get_instance())

            return checker

        return wrapper

    return make_rule_wrapper


class Checker(RuleRunner, CheckerInstence):
    def __init__(self, instance=EnumInstance.NO_INSTANCE, converter=None) -> None:
        RuleRunner.__init__(self)
        CheckerInstence.__init__(self, instance, converter)

    def check(self, value, will_raise=False) -> CheckResult:
        self.instance = value
        is_pass = self.convert_instance() and self.implement_check(self)
        if not is_pass and will_raise:
            raise ValueError(is_pass)
        return is_pass

    @rule(err_msg="value is None")
    def not_none(self) -> Union["Checker", CheckResult]:
        return self.instance is not None

    @rule(err_msg="value is not None")
    def is_none(self) -> Union["Checker", CheckResult]:
        return self.instance is None

    @rule()
    def not_eq(self, cmp_value) -> Union["Checker", CheckResult]:
        return self.instance != cmp_value, f"equal {cmp_value}"

    @rule()
    def eq(self, cmp_value) -> Union["Checker", CheckResult]:
        return self.instance == cmp_value, f"not equal {cmp_value}?"

    @rule()
    def is_type(self, *types) -> Union["Checker", CheckResult]:
        return self.not_none() and isinstance(self.instance, types), f"is not {types}"

    @rule()
    def any(self, *rules: "Checker") -> Union["Checker", CheckResult]:
        is_pass = CheckResult()
        for rule in rules:
            if self.running_default:
                rule.set_recorder(self.recorder)
            is_pass = rule.check(self.instance)
            if is_pass:
                if not self.running_default:
                    self.recorder.union(rule.get_recorder())
                return is_pass

        return is_pass

    @rule()
    def anti(self, rule: "Checker") -> Union["Checker", CheckResult]:
        rule.set_recorder(self.recorder)
        is_pass = rule.check(self.instance)

        return not is_pass, f"not {str(is_pass)}"
