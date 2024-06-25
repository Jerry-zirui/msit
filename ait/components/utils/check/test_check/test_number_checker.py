import pytest
from ait.ait.components.utils.check.number_checker import NumberChecker, NumberRule


# 测试 NumberChecker 类的 is_number 方法
def test_is_number():
    num_checker = NumberChecker(10)
    assert num_checker.is_number() == (True, "")
    num_checker = NumberChecker(10.989)
    assert num_checker.is_number() == (True, "")
    num_checker = NumberChecker("&&^")
    assert num_checker.is_number() == (False, "Not number")


def test_is_positive():
    positive_checker = NumberChecker(10)
    assert positive_checker.is_positive() == (True, "")
    positive_checker = NumberChecker(-10)
    assert positive_checker.is_positive() == (False, "Not Positive")


def test_is_negative():
    negative_checker = NumberChecker(-2)
    assert negative_checker.is_negative() == (True, "")
    negative_checker = NumberChecker(2.7)
    assert negative_checker.is_negative() == (False, "Not Negative")


def test_is_zero():
    zero_checker = NumberChecker(0)
    assert zero_checker.is_zero() == (True, "")
    zero_checker = NumberChecker(100)
    assert zero_checker.is_zero() == (False, "Not Zero")


def test_is_even():
    even_checker = NumberChecker(2)
    assert even_checker.is_even() == (True, "")
    even_checker = NumberChecker(3)
    assert even_checker.is_even() == (False, "Not even")


def test_is_prime():
    prime_checker = NumberChecker(2)
    assert prime_checker.is_prime() == (True, "")
    prime_checker = NumberChecker(4)
    assert prime_checker.is_prime() == (False, "Not Prime")
    prime_checker = NumberChecker(1)
    assert prime_checker.is_prime() == (False, "Not Prime")


def test_is_divisible_by():
    divisible_checker = NumberChecker(2)
    assert divisible_checker.is_divisible_by(10) == (True, "")
    divisible_checker = NumberChecker(3)
    assert divisible_checker.is_divisible_by(10) == (False, "Not Divisible")


def test_is_within_range():
    within_range_checker = NumberChecker(2)
    assert within_range_checker.is_within_range(3, 4) == (True, "")
    within_range_checker = NumberChecker(5)
    assert within_range_checker.is_within_range(3, 4) == (False, "Not Within Range")


def test_perfect_square():
    perfect_square_checker = NumberChecker(4)
    assert perfect_square_checker.is_perfect_square() == (True, "")
    perfect_square_checker = NumberChecker(2)
    assert perfect_square_checker.is_perfect_square() == (False, "Not Perfect Square")


def test_is_fibonacci():
    fibonacci_checker = NumberChecker(1)
    assert fibonacci_checker.is_fibonacci() == (True, "")
    fibonacci_checker = NumberChecker(7)
    assert fibonacci_checker.is_fibonacci() == (False, "Not Fibonacci")


def test_check():
    check_checker = NumberRule().number().positive().check(2)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().negative().check(-2)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().zero().check(0)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().even().check(4)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().prime().check(3)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().divisible_by(6).check(3)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().within_range(6, 8).check(7)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().perfect_square().check(9)
    assert check_checker == (True, "")
    check_checker = NumberRule().number().fibonacci().check(8)
    assert check_checker == (True, "")
