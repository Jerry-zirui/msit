import pytest

from components.utils.check.list_checker import ListChecker


@pytest.mark.parametrize("param, value", [
    ([1, [2, 3]], True),
    ([], True),
    (1, False),
])
def test_is_list(param, value):
    list_checker = ListChecker(param)
    assert list_checker.is_list().passed is value


@pytest.mark.parametrize("param, value", [
    ([1, 2, 3], True),
    ([], False),
])
def test_is_list_empty(param, value):
    list_checker = ListChecker(param)
    assert list_checker.is_list_empty().passed is value


@pytest.mark.parametrize("param, exp_type, value", [
    ([1, 2, 3], int, True),
    (["a", "b", "c"], str, True),
    (["a", 2, "c"], int, False),
])
def test_is_element_type_valid(param, exp_type, value):
    list_checker = ListChecker(param)
    assert list_checker.is_element_type_valid(exp_type).passed is value


@pytest.mark.parametrize("param, min_length, max_length, value", [
    ([1, 2, 3], 3, None, True),
    ([1, 2, 3], None, 3, True),
    ([1, 2, 3], 1, 4, True),
    ([1, 2, 3], 2, 2, False),
])
def test_is_length_valid(param, min_length, max_length, value):
    list_checker = ListChecker(param)
    assert list_checker.is_length_valid(min_length, max_length).passed is value
