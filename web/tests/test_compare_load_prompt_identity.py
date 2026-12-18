import pytest

from tensorfold_web import compare


def load_run(asked):
    return {"id": "run", "mode": "load", "model": "model", "suites": ["code", "chat"],
            "results": [{"suite": "load", "prompt": f"1x{index}.0", "asked": prompt,
                         "draft": True, "text": "reply", "m": {"tps": 10.0}}
                        for index, prompt in enumerate(asked)]}


def test_matching_wave_positions_do_not_pair_different_prompts():
    a = load_run(["code/first", "chat/first"])
    b = load_run(["chat/first", "code/first"])
    with pytest.raises(compare.Refused, match="no prompt in common"):
        compare.compare(a, b)


def test_only_matching_actual_prompts_contribute_to_the_comparison():
    a = load_run(["code/first", "chat/first"])
    b = load_run(["chat/first", "chat/first"])
    result = compare.compare(a, b)
    assert [row["prompt"] for row in result["pairs"]] == ["1x1.0"]
    assert result["same_text"] == 1


def test_identical_load_workloads_still_pair_every_position():
    run = load_run(["code/first", "chat/first"])
    assert len(compare.compare(run, run)["pairs"]) == 2
