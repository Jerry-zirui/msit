import pytest
from components.utils.check import Rule, NumberChecker


@pytest.mark.parametrize(
    "vrange, value, res",
    [
        ((1.2, 3.4), 2.0, True),
        ((1.2, 3.4), "2", True),
        ((1.2, 3.4), "5.2", False),
        ((1.2, 3.4), 5.0, False),
        ((1.2, 3.4), "ERW", False),
    ],
)
def test_rule_given_to_float_when_any_then_pass(vrange, value, res):
    assert bool(Rule.to_float().in_range(*vrange).check(value)) == res


@pytest.mark.parametrize(
    "vrange, value, res",
    [
        ((1.2, 3.4), "2.0", False),
        ((1.2, 3.4), 2.0, True),
        ((1.2, 3.4), "2", True),
        ((1.2, 3.4), "5.2", False),
        ((1.2, 3.4), 5, False),
        ((1.2, 3.4), "ERW", False),
    ],
)
def test_rule_given_to_int_when_any_then_pass(vrange, value, res):
    assert bool(Rule.to_int().in_range(*vrange).check(value)) == res


def test_rule_given_num_when_any_then_pass():
    assert Rule.num().check(2.3)
    assert not Rule.num().check("2.3")


def test_rule_given_str_when_any_then_pass():
    assert not Rule.str().check(2.3)
    assert Rule.str().check("2.3")


def test_rule_given_dict_when_any_then_pass():
    assert not Rule.dict().check("2.3")
    assert Rule.dict().is_key_exists_in_dict("ss").check({"ss": 2.3})


def test_rule_given_obj_when_any_then_pass():
    assert not Rule.obj(float).check("2.3")
    assert Rule.obj(str).check("2.3")
    assert Rule.obj(NumberChecker).is_value_valid("instance", Rule.num()).check(NumberChecker(2.3))
