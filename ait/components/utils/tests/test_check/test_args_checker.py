import pytest

from components.utils.check.args_checker import ArgsChecker


@pytest.mark.parametrize("param1, param2, value, msg", [
    ({"a": 1}, dict, True, "pass"),
    (10.4, float, True, "pass"),
    ("a", int, False, f"The type of input is not {int}"),
])
def test_is_args_type_valid(param1, param2, value, msg):
    args_checker = ArgsChecker(param1)
    assert args_checker.is_args_type_valid(param2).is_pass == value
    assert str(args_checker.is_args_type_valid(param2)) == msg
