import pytest

from tensorfold_web.myelin_hive_match import target_matches_live

SHAPE = {"id": 3, "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode", "external_sums": True}
OPEN = {"id": 1, "kind": "mlp_xs", "k": 5120, "n": 17408, "xs": True}


def _genome(target: dict) -> dict:
    return {"hardware": {"chip_norm": "apple-m5-max", "backend": "metal4"}, "target": target}


MATMUL = _genome({"kind": "matmul", "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode",
                  "external_sums": True})
OPEN_G = _genome({"kind": "open", "role": "mlp_xs", "k": 5120, "n": 17408, "xs": True})


def _live(**rows) -> dict:
    return {"chip": "Apple M5 Max", "backend": "metal", **rows}


@pytest.mark.parametrize("bad", [
    {**SHAPE, "id": 9, "n": None},
    {**SHAPE, "id": 9, "group": "sixty-four"},
    {**SHAPE, "id": None},
    {key: v for key, v in SHAPE.items() if key != "id"},
    "shape",
    7,
    None,
])
def test_an_unreadable_shape_row_is_passed_over_and_the_good_one_still_matches(bad):
    assert target_matches_live(MATMUL, _live(shapes=[bad, SHAPE])) == ("matmul", 3)
    assert target_matches_live(MATMUL, _live(shapes=[bad])) is None


@pytest.mark.parametrize("bad", [
    {**OPEN, "id": 9, "k": None},
    {**OPEN, "id": 9, "n": [17408]},
    {**OPEN, "id": "one"},
    "open",
    None,
])
def test_an_unreadable_open_kernel_row_is_passed_over(bad):
    assert target_matches_live(OPEN_G, _live(open_kernels=[bad, OPEN])) == ("open", 1)
    assert target_matches_live(OPEN_G, _live(open_kernels=[bad])) is None


@pytest.mark.parametrize("rows", [{"id": 3}, "shapes", 5, True])
def test_rows_that_are_not_a_list_match_nothing(rows):
    assert target_matches_live(MATMUL, _live(shapes=rows)) is None
    assert target_matches_live(OPEN_G, _live(open_kernels=rows)) is None


def test_a_genome_size_that_is_not_a_number_matches_no_row():
    for key, value in (("n", None), ("group", "x"), ("bits", {})):
        g = _genome({**MATMUL["target"], key: value})
        assert target_matches_live(g, _live(shapes=[SHAPE, {**SHAPE, "id": 4, key: value}])) is None, key
    assert target_matches_live(_genome({**OPEN_G["target"], "k": None}), _live(open_kernels=[OPEN])) is None


def test_sizes_given_as_whole_number_text_or_floats_still_match():
    assert target_matches_live(MATMUL, _live(shapes=[{**SHAPE, "n": "34816", "k": 5120.0}])) == ("matmul", 3)
    assert target_matches_live(OPEN_G, _live(open_kernels=[{**OPEN, "id": "1"}])) == ("open", 1)
