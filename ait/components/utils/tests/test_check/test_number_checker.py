import pytest
from components.utils.check.number_checker import NumberChecker


@pytest.mark.parametrize("param,value", [
    (10, "pass"),
    (10.989, "pass"),
    ("223", "not number")
])
def test_is_number(param, value):
    num_checker = NumberChecker(param)
    assert num_checker.is_number() == value


@pytest.mark.parametrize("param,value", [
    (10, "pass"),
    (10.1, "not integer")
])
def test_is_int(param, value):
    positive_checker = NumberChecker(param)
    assert positive_checker.is_int() == value


@pytest.mark.parametrize("param,value", [
    (2.7, "pass"),
    (1, "not float")
])
def test_is_float(param, value):
    negative_checker = NumberChecker(param)
    assert negative_checker.is_float() == value


@pytest.mark.parametrize("param,value", [
    (0, "pass"),
    (100, "not zero")
])
def test_is_zero(param, value):
    zero_checker = NumberChecker(param)
    assert zero_checker.is_zero() == value


@pytest.mark.parametrize("param1,param2,value", [
    (2, 10, "pass"),
    (4, 15, "not prime")
])
def test_is_divisible_by(param1, param2, value):
    divisible_checker = NumberChecker(param1)
    assert divisible_checker.is_divisible_by(param2) == value


@pytest.mark.parametrize("param1,param2,param3,value", [
    (2, 3, 4, "pass"),
    (4, 1, 2, "not between 1 and 2")
])
def test_is_within_range(param1, param2, param3, value):
    within_range_checker = NumberChecker(param1)
    assert within_range_checker.is_within_range(param2, param3) == value

