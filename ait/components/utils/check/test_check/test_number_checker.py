import pytest
from ait.ait.components.utils.check.number_checker import NumberChecker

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

# def test_is_within_range():

