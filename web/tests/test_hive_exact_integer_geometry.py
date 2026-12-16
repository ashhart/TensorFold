import copy

import pytest

from tensorfold_web.myelin_hive_match import target_matches_live


def objects(kind):
    target = {"kind": "matmul", "n": 64, "k": 32, "bits": 4, "group": 16, "phase": "decode"}
    if kind == "open":
        target = {"kind": "open", "role": "mlp_xs", "n": 64, "k": 32}
    row = {**target, "id": 3}
    if kind == "open":
        row["kind"] = row.pop("role")
    genome = {"hardware": {"chip_norm": "apple-m5-max", "backend": "metal"}, "target": target}
    live = {"chip": "Apple M5 Max", "backend": "metal", "shapes" if kind == "matmul" else "open_kernels": [row]}
    return genome, live, row


@pytest.mark.parametrize("kind", ["matmul", "open"])
@pytest.mark.parametrize("side", ["target", "live"])
@pytest.mark.parametrize("field", ["n", "k"])
def test_fractional_dimensions_cannot_match_truncated_whole_numbers(kind, side, field):
    genome, live, row = objects(kind)
    changed = genome["target"] if side == "target" else row
    changed[field] += 0.5
    assert target_matches_live(genome, live) is None


@pytest.mark.parametrize("kind", ["matmul", "open"])
@pytest.mark.parametrize("bad_id", [3.5, True, False])
def test_non_integer_dispatch_ids_are_skipped_before_a_valid_row(kind, bad_id):
    genome, live, row = objects(kind)
    key = "shapes" if kind == "matmul" else "open_kernels"
    live[key].insert(0, {**row, "id": bad_id})
    assert target_matches_live(genome, live) == (kind, 3)
    live[key].pop()
    assert target_matches_live(genome, live) is None


@pytest.mark.parametrize("bad", [True, False])
def test_booleans_cannot_name_tensor_dimensions(bad):
    genome, live, row = objects("matmul")
    genome["target"]["bits"] = int(bad)
    row["bits"] = bad
    assert target_matches_live(genome, live) is None


@pytest.mark.parametrize("kind", ["matmul", "open"])
def test_integral_floats_and_numeric_text_keep_matching(kind):
    genome, live, row = objects(kind)
    row.update(n="64", k=32.0, id="3")
    original = copy.deepcopy((genome, live))
    assert target_matches_live(genome, live) == (kind, 3)
    assert (genome, live) == original
