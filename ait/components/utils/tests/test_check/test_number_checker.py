import pytest
from ait.ait.components.utils.check.number_checker import NumberChecker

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
    (-10, "not positive")
])
def test_is_positive(param, value):
    positive_checker = NumberChecker(param)
    assert positive_checker.is_positive() == value


@pytest.mark.parametrize("param,value", [
    (-1, "pass"),
    (2.7, "not negative")
])
def test_is_negative(param, value):
    negative_checker = NumberChecker(param)
    assert negative_checker.is_negative() == value


@pytest.mark.parametrize("param,value", [
    (0, "pass"),
    (100, "not zero")
])
def test_is_zero(param, value):
    zero_checker = NumberChecker(param)
    assert zero_checker.is_zero() == value


@pytest.mark.parametrize("param,value", [
    (2, "pass"),
    (3, "not even")
])
def test_is_even(param, value):
    even_checker = NumberChecker(param)
    assert even_checker.is_even() == value


@pytest.mark.parametrize("param,value", [
    (2, "pass"),
    (4, "not prime"),
    (1, "not prime")
])
def test_is_prime(param, value):
    prime_checker = NumberChecker(param)
    assert prime_checker.is_prime() == value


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


@pytest.mark.parametrize("param,value", [
    (4, "pass"),
    (2, "not perfect square")
])
def test_perfect_square(param, value):
    perfect_square_checker = NumberChecker(param)
    assert perfect_square_checker.is_perfect_square() == value


@pytest.mark.parametrize("param,value", [
    (1, "pass"),
    (7, "not fibonacci")
])
def test_is_fibonacci(param, value):
    fibonacci_checker = NumberChecker(param)
    assert fibonacci_checker.is_fibonacci() == value

