from tensorfold_web.bench_sampling import summarize


def reply(index, *, wave=0, error=None, tokens=100):
    return {"suite": "load", "prompt": f"2x{wave}.{index}", "draft": True,
            "concurrency": 2, "wave": wave, "wave_s": 2.0, "error": error,
            "m": {"tokens": tokens, "tps": 50.0, "ttft_client": 0.1}}


def test_a_failed_reply_makes_its_wave_throughput_unknown():
    rows = [reply(0), reply(1, error="connection lost", tokens=None)]
    level = summarize(rows)["load"][0]
    assert level["total_tps"] is None
    assert level["errors"] == 1 and level["requests"] == 2
    assert level["per_request_tps"] == 50.0


def test_a_partial_wave_does_not_claim_the_requested_concurrency():
    level = summarize([reply(0)])["load"][0]
    assert level["total_tps"] is None


def test_complete_waves_remain_measured_beside_a_failed_wave():
    rows = [reply(0, tokens=300), reply(1, tokens=300),
            reply(0, wave=1), reply(1, wave=1, error="cut", tokens=None)]
    assert summarize(rows)["load"][0]["total_tps"] == 300.0


def test_a_complete_wave_still_requires_all_engine_token_counts():
    assert summarize([reply(0), reply(1, tokens=None)])["load"][0]["total_tps"] is None
