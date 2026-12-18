"""An approved fact in the first person meets the engine's "the user ..." reading whatever its verb's ending."""

import pytest

from tensorfold_web import living


@pytest.mark.parametrize(("approved", "found"), [
    ("I watch birds.", "The user watches birds."),
    ("I wash my car on Sundays.", "The user washes my car on Sundays."),
    ("I miss Lisbon.", "The user misses Lisbon."),
    ("I fix bikes.", "The user fixes bikes."),
    ("I buzz the door.", "The user buzzes the door."),
    ("I go to the gym at six.", "The user goes to the gym at six."),
    ("I fly gliders.", "The user flies gliders."),
    ("I study Welsh.", "The user studies Welsh."),
    ("I carry an inhaler.", "The user carries an inhaler."),
])
def test_an_es_or_ies_verb_meets_its_first_person_form(approved, found):
    assert living.canonical(approved) == living.canonical(found)
    assert living.matches_approved(approved, [{"text": found}])


@pytest.mark.parametrize(("approved", "found"), [
    ("I untie knots.", "The user unties knots."),
    ("I ache after running.", "The user aches after running."),
    ("I cache files.", "The user caches files."),
    ("I tie flies.", "The user ties flies."),
    ("I lie awake.", "The user lies awake."),
    ("I use Linux.", "The user uses Linux."),
    ("I lose my keys.", "The user loses my keys."),
    ("I axe old code.", "The user axes old code."),
    ("I doze on trains.", "The user dozes on trains."),
    ("I canoe on lakes.", "The user canoes on lakes."),
    ("I dye wool.", "The user dyes wool."),
])
def test_a_verb_that_keeps_its_final_e_still_meets(approved, found):
    assert living.canonical(approved) == living.canonical(found)
    assert living.matches_approved(approved, [{"text": found}])


@pytest.mark.parametrize(("approved", "found"), [
    ("I live in Paris.", "The user lives in Paris."),
    ("I play chess.", "The user plays chess."),
    ("I agree to it.", "The user agrees to it."),
    ("I see my sister on Fridays.", "The user sees my sister on Fridays."),
])
def test_plain_s_verbs_still_meet_as_before(approved, found):
    assert living.matches_approved(approved, [{"text": found}])


@pytest.mark.parametrize(("approved", "found"), [
    ("I watch birds.", "The user feeds birds."),
    ("I fly gliders.", "The user flew gliders."),
    ("I hope to sail.", "The user hops to sail."),
    ("I dye my hair.", "The user dies my hair."),
    ("I ache after running.", "The user acts after running."),
])
def test_a_different_verb_still_does_not_meet(approved, found):
    assert not living.matches_approved(approved, [{"text": found}])


def test_one_approved_fact_still_meets_only_one_reading():
    found = [{"text": "The user caches files."}, {"text": "The user unties knots."}]
    assert not living.matches_approved("I cache files.", found)
