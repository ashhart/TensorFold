import pytest

from tensorfold_web import settings


@pytest.mark.parametrize("field", ["budget_fraction", "energy_price"])
@pytest.mark.parametrize("value", [10**400, -(10**400)], ids=["large-positive", "large-negative"])
def test_oversized_integer_settings_raise_the_public_validation_error(field, value):
    with pytest.raises(ValueError, match=field):
        settings.validate({field: value})


@pytest.mark.parametrize("field,value", [("budget_fraction", 0.7), ("energy_price", 1),
                                         ("budget_fraction", None), ("energy_price", None)])
def test_supported_numbers_and_null_keep_their_meaning(field, value):
    assert settings.validate({field: value}) == {field: value}


@pytest.mark.parametrize("field,value", [("budget_fraction", True), ("energy_price", False),
                                         ("budget_fraction", float("nan")), ("energy_price", float("inf"))])
def test_other_invalid_numbers_remain_refused(field, value):
    with pytest.raises(ValueError, match=field):
        settings.validate({field: value})
