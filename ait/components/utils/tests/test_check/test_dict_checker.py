import pytest

from components.utils.check.dict_checker import DictChecker
from components.utils.check.number_checker import NumberChecker


@pytest.mark.parametrize("param, value, msg", [
    ({"a": 1}, True, "pass"),
    ({}, True, "pass"),
    ("a", False, "Input object is not a dict."),
])
def test_is_dict(param, value, msg):
    dict_checker = DictChecker(param)
    assert dict_checker.is_dict().is_pass == value
    assert str(dict_checker.is_dict()) == msg


@pytest.mark.parametrize("param, value, msg", [
    ({"a": 1}, True, "pass"),
    ({}, False, "Dict is empty."),
])
def test_is_dict_empty(param, value, msg):
    dict_checker = DictChecker(param)
    assert dict_checker.is_dict_empty().is_pass == value
    assert str(dict_checker.is_dict_empty()) == msg


@pytest.mark.parametrize("param1, param2, value, msg", [
    ({"a": {"b": 1}}, "b", True, "pass"),
    ({"a": {"b": 1}}, "c", False, "Key='c' is not in the dict."),
])
def test_is_key_exists_in_dict(param1, param2, value, msg):
    dict_checker = DictChecker(param1)
    assert dict_checker.is_key_exists_in_dict(param2).is_pass == value
    assert str(dict_checker.is_key_exists_in_dict(param2)) == msg


@pytest.mark.parametrize("param1, param2, param3, value, msg", [
    ({"a": 1}, "a", NumberChecker().is_number(), True, "pass"),
    ({"a": {"b": 1}}, "a", DictChecker().is_dict(), True, "pass"),
    ({"a": {"b": 1}}, "a", DictChecker().is_key_exists_in_dict("c"), False, "Key='c' is not in the dict."),
])
def test_is_value_valid(param1, param2, param3, value, msg):
    dict_checker = DictChecker(param1)
    assert dict_checker.is_value_valid(key=param2, check_rule=param3).is_pass == value
    assert str(dict_checker.is_value_valid(key=param2, check_rule=param3)) == msg


@pytest.mark.parametrize("param1, param2, param3, value, msg", [
    ({"a": {"b": 1}}, "a", str, True, "pass"),
    ({"a": {"b": 1}}, "a", int, False, f"The type of key is not {int}"),
])
def test_is_key_type_valid(param1, param2, param3, value, msg):
    dict_checker = DictChecker(param1)
    assert dict_checker.is_key_type_valid(param2, param3).is_pass == value
    assert str(dict_checker.is_key_type_valid(param2, param3)) == msg


@pytest.mark.parametrize("param1, param2, param3, value, msg", [
    ({"a": {"b": 1}}, "a", dict, True, "pass"),
    ({"a": {"b": 1}}, "a", int, False, f"The type of value is not {int}"),
])
def test_is_value_type_valid(param1, param2, param3, value, msg):
    dict_checker = DictChecker(param1)
    assert dict_checker.is_value_type_valid(param2, param3).is_pass == value
    assert str(dict_checker.is_value_type_valid(param2, param3)) == msg