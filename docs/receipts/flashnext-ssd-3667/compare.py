"""Verify the saved Flash Next SSD request results and print matched medians."""
import hashlib
import gzip
import json
import statistics
from pathlib import Path


def main() -> None:
    root = Path(__file__).parent
    data = json.loads(gzip.decompress((root / "data.json.gz").read_bytes()))
    prompts = json.loads(gzip.decompress((root / "prompts.json.gz").read_bytes()))
    rows = data["rows"]
    assert len(prompts["long"]) == 16384
    assert len(prompts["short"]) == 23
    expected = {(side, workload, run) for side in ("base", "head")
                for workload in ("prefill", "decode") for run in (1, 2)}
    assert {(r["side"], r["workload"], r["run"]) for r in rows} == expected
    assert len(rows) == len(expected)
    for row in rows:
        assert row["cached_tokens"] == 0
        assert row["prompt_tokens"] == len(prompts["long" if row["workload"] == "prefill" else "short"])
        assert len(row["token_ids"]) == row["completion_tokens"] == (32 if row["workload"] == "prefill" else 256)
        digest = hashlib.sha256(",".join(map(str, row["token_ids"])).encode()).hexdigest()
        assert digest == row["token_sha256"]
    for workload in ("prefill", "decode"):
        group = [r for r in rows if r["workload"] == workload]
        assert all(r["token_ids"] == group[0]["token_ids"] for r in group)
        for side in ("base", "head"):
            part = [r for r in group if r["side"] == side]
            median = lambda key: statistics.median(r[key] for r in part)
            print(workload, side, "wall_s", round(median("wall_seconds"), 2),
                  "ttft_s", round(median("ttft_seconds"), 2),
                  "prefill_tok_s", round(statistics.median(r["prompt_tokens"] / r["prefill_seconds"] for r in part), 2),
                  "decode_tok_s", round(statistics.median((r["completion_tokens"] - 1) / r["decode_seconds"] for r in part), 2))
        print(workload, "identical tokens", len(group[0]["token_ids"]), group[0]["token_sha256"])
    assert data["environment"]["restored_server_healthy"]


if __name__ == "__main__":
    main()
