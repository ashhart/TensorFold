# Qwen4 CUDA UTQ kernels and expert overlap

Measured on 2027-01-02 with one RTX PRO 6000 Blackwell Max-Q (SM120, 300 W),
Linux x86-64, driver 595.112.07, Zig 0.17.0 and nvcc 13.2.86.

| Revision | Commit | Native binary SHA-256 |
|---|---|---|
| Base | `c136a003a32113e4f9677a2c081ce8abfd61fb36` | `c770cea547c4374e35f89f20179d9cf69647620ae53d12da308095265b2082f6` |
| Head | `ea7eb57e41f9ccc62cf619452164b51a9f2499fe` | `e5f8b4ccf5432402626c46bc6bf594a9f15ac16f359f245a4d93e07d18a6e6af` |

Both servers loaded `swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G@e05050f1d124a7907b26663fcfa82a7b43cf4ef1`.
The local checkpoint includes the PLE donor shard. All 54 shard hashes in the UTQ manifest matched.

## Served results

Each column B1, H1, H2 and B2 represents a fresh server in run order.
Each arm's mean gives both boots equal weight. The last column gives the smaller
of the two matched throughput changes, H1 against B1 and H2 against B2.

| Workload | B1 | H1 | H2 | B2 | Base mean | Head mean | Change | Lower pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C=1 output tok/s | 197.349 | 214.774 | 214.723 | 197.935 | 197.642 | 214.749 | +8.66% | +8.48% |
| C=8 output tok/s | 317.416 | 360.299 | 360.558 | 317.402 | 317.409 | 360.428 | +13.55% | +13.51% |
| 4K input tok/s | 7138.188 | 7150.296 | 7265.761 | 7056.194 | 7097.191 | 7208.028 | +1.56% | +0.17% |
| 8K input tok/s | 7132.602 | 7143.590 | 7271.760 | 7009.895 | 7071.248 | 7207.675 | +1.93% | +0.15% |
| 4096 TTFT (ms) | 573.82 | 572.84 | 563.74 | 580.48 | 577.15 | 568.29 | -1.53% | — |
| 8192 TTFT (ms) | 1148.53 | 1146.76 | 1126.55 | 1168.63 | 1158.58 | 1136.66 | -1.89% | — |

The short tests use a context of 8192 and count generated tokens per wall
second, including prompt processing. C=8 is the concurrency limit. Four supported
requests generated tokens. Both arms refused the logprobs request. Each boot
starts with one discarded greedy prose request. Drafts and the prompt cache
are off. The first full server boot is also discarded.

| Receipt | Base spread | Slowest head vs fastest base | Strict verification |
|---|---:|---:|---|
| [perf-receipt.json](perf-receipt.json) | 0.30% | +8.48% | PASS |
| [perf-receipt-c8.json](perf-receipt-c8.json) | 0.004% | +13.51% | PASS |
| [prompt-4k-rtx-pro-6000.json](prompt-4k-rtx-pro-6000.json) | 1.16% | +0.17% | PASS |
| [prompt-8k-rtx-pro-6000.json](prompt-8k-rtx-pro-6000.json) | 1.75% | +0.15% | PASS |

### Exactness and individual requests

All four supported challenge prompts matched token for token across all boots.
The alternate seed changed the control sequence. The challenge SHA-256 is
`0499868194dd9fd5a8af1f310382d2b62c27864a70d4edbe596d1efbce2bc809`.

The table shows the first base and first head boot retained by the receipt
assembler. Decode rates exclude time to first token. Concurrent requests
share the device, so an individual rate can move differently from total throughput.

| Limit | Prompt | Tokens | Base decode tok/s | Head decode tok/s | Change | Base TTFT (ms) | Head TTFT (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `code_greedy` | 128 | 218.21 | 235.27 | +7.82% | 57.3 | 49.8 |
| 1 | `prose_greedy` | 128 | 221.61 | 238.86 | +7.78% | 53.9 | 44.8 |
| 1 | `prose_seeded` | 64 | 216.59 | 233.66 | +7.88% | 53.4 | 44.2 |
| 1 | `reasoning_greedy` | 128 | 219.12 | 236.64 | +7.99% | 60.1 | 50.8 |
| 8 | `code_greedy` | 128 | 102.64 | 115.76 | +12.78% | 163.0 | 136.8 |
| 8 | `prose_greedy` | 128 | 94.43 | 106.94 | +13.24% | 54.9 | 45.7 |
| 8 | `prose_seeded` | 64 | 83.85 | 96.22 | +14.75% | 106.6 | 88.3 |
| 8 | `reasoning_greedy` | 128 | 107.59 | 121.20 | +12.65% | 220.3 | 185.8 |

In this first pair, all four requests improved in both decode rate and time
to first token at each concurrency limit. The pack generated 448 tokens per
round, including reasoning tokens. All four requests reached their length
caps. This measures throughput under a fixed budget and says nothing about
answer quality or eight simultaneous generations.

### Cold prefill

A separate ABBA block used a context of 16384. Each boot alternated three
4096-token and three 8192-token inputs with distinct first tokens. Each request
returned 16 greedy tokens with zero cached tokens. Throughput divides the
input length by the mean client time to first token for that boot. It includes
request overhead. The same boots ran the challenge pack after cold timing.

The cold files store the challenge checks under `prompts` and the actual cold
measurements under `rounds[].trials`. Input hashes cover the canonical JSON token
arrays. Each trial's input and output token hashes matched across all four boots.
The table compares the two-boot mean client TTFT for each independent prompt.

| Length | Trial | Base (ms) | Head (ms) | TTFT change | Output token SHA-256 |
|---|---:|---:|---:|---:|---|
| 4096 | 0 | 596.76 | 583.38 | -2.24% | `657904eea55092bfd26630d92be85ada2951486dba2531f7f3e829ab6e7324b7` |
| 4096 | 1 | 572.45 | 561.41 | -1.93% | `e0cdb8e43d64eb28550674bee1fcd85eb58f325cf4dc558244fea34681060806` |
| 4096 | 2 | 562.24 | 560.08 | -0.38% | `9227a08e008825424be1152fc34558849fd1fec88a3fd4b81960d78b458a9dfd` |
| 8192 | 0 | 1172.70 | 1145.56 | -2.31% | `088e7e013d6b0537803698fb744ede7ddaf8d23d5f5d0095cfa8c77f4086b9fc` |
| 8192 | 1 | 1160.86 | 1138.69 | -1.91% | `072c0990d74ea346c18f9a4c52bebb99009970476a3c80d363e1bef4e4d6c467` |
| 8192 | 2 | 1142.19 | 1125.71 | -1.44% | `072c0990d74ea346c18f9a4c52bebb99009970476a3c80d363e1bef4e4d6c467` |

The cold gains are small relative to the base spread. In the first pair,
4K trials 1 and 2 took 4.89 and 4.58 ms longer on the head. The 8K trials
0 and 1 took 0.12 and 7.24 ms longer. All six trials improved in the second
pair. The first pair improved only 0.17% at 4K and 0.15% at 8K in aggregate.
These two lengths share four boots, so their results are correlated.

## Device checks

The SM120 UTQ filter passed gates 1–4 for 26 of 26 cases. All 26 controls
failed at their planted gates. There were zero known findings and zero limit
problems across 145 UTQ launches and two device checks for thread and shared
memory limits per block. The router pair
matched the single-row kernel. The 128-row prefill path matched independent
64-row per-rate launches. Each dense and grouped decode replacement matched
its reference bytes.

The overlap test compared 33,771,520 BF16 logits at widths 1 through 16.
Serial and overlapped execution matched at 0 ULP, including eight captures
and eight confirmed replays at widths 1 through 8. Widths 9 through 16 ran
eagerly. The logit SHA-256 was
`2b27fb310b18c2de8880a90cac0a00f04588c6308e4b9fbda984bc5bad2d0214`.

All 145 UTQ entries matched the register counts, static shared bytes and
thread bounds in `utq_cuda_132.zig` on each target. Every entry had zero
stack, local memory, spill stores and spill loads. The 17 source dependencies
contained no shared-memory spill directive. SM80 uses one in-flight grouped
weight tile to avoid spilling. Only SM120 ran device tests.

| SM | Entries | Peak registers per thread | Peak static bytes | Grouped registers | Mixed prefill registers |
|---|---:|---:|---:|---:|---:|
| 80 | 145 | 168 | 49152 | 76 | 168 |
| 86 | 145 | 168 | 49152 | 96 | 168 |
| 89 | 145 | 168 | 49152 | 96 | 168 |
| 120 | 145 | 128 | 49152 | 64 | 128 |
| 121 | 145 | 128 | 49152 | 64 | 128 |

## Reproduction

Build the native binary at each revision. Set `NVCC` to the compiler path
and `MODEL` to the pinned checkpoint. Run the test runner and cubin audit
at the measured head. The debug test runner is separate from the two
optimized production servers. Save each native executable from
`zig-out/native/bin/tensorfold-native` before building the other revision.

```sh
zig build native -Doptimize=fast -Dsm=120 -Dnvcc="$NVCC"
zig build cuda-test-runner -Doptimize=debug -Dsm=120 -Dnvcc="$NVCC"
zig-out/bin/tf-cuda-test kernel-contract utq
zig-out/bin/tf-cuda-test qwen4-utq-overlap "$MODEL"
for sm in 80 86 89 120 121; do
    "$NVCC" -cubin -arch=sm_$sm -Xptxas=-v -std=c++20 -O3 --expt-relaxed-constexpr \
        -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
        -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
        --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -Izig/kernels/cuda \
        -MD -MF "$sm.d" -o "$sm.cubin" zig/kernels/cuda/utq.cu 2>"$sm.log"
    cuobjdump -elf "$sm.cubin" > "$sm.elf"
done
```

Export `BASE_BIN`, `HEAD_BIN`, `MODEL` and `OUT` as absolute paths. Use an
empty output directory. Run from the measured head with the GPU reserved.

```sh
export BASE_SHA=c136a003a32113e4f9677a2c081ce8abfd61fb36
export HEAD_SHA=ea7eb57e41f9ccc62cf619452164b51a9f2499fe
PYTHONPATH=tools python3 -B - <<'PY'
import json, os, statistics
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import perf_receipt as pr
import perf_receipt_multi as multi
import perf_receipt_server as server
import bench_prompt16_smallm_tokens as cold

out = Path(os.environ["OUT"])
out.mkdir(exist_ok=True)
base, head = os.environ["BASE_SHA"], os.environ["HEAD_SHA"]
chip = "rtx-pro-6000-blackwell-maxq"
checkpoint = "swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G@e05050f1d124a7907b26663fcfa82a7b43cf4ef1"
expected = "0499868194dd9fd5a8af1f310382d2b62c27864a70d4edbe596d1efbce2bc809"
model = "local-model"
source = Path("README.md").read_text() * 4
order = pr._abba_order(1)
bins = {a: os.environ[a.upper() + "_BIN"] for a in set(order)}
digests = {a: pr.sha256_file(b) for a, b in bins.items()}
print(digests, flush=True)

def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

def launch(arm, c, context):
    args = ["--backend", "cuda", "--no-pull", "--no-update-check", "--name", model,
            "--no-drafts", "--parallel", str(c), "--context", str(context)]
    return server.start_server(bins[arm], os.environ["MODEL"], pr._free_port(), args)

def close(proc, name):
    proc.terminate()
    proc.wait(timeout=90)
    (out / (name + ".log")).write_text(server.read_log_tail(proc._tf_log_file, 200000, 300000))
    server.close_log(proc)

def pack(url, arm, profile, c):
    return multi.record_rank_group(SimpleNamespace(
        arm=arm, url=url, rank_group="rg0", served_model=model, draft=False,
        world_size=1, topology="single-" + chip, checkpoint_id=checkpoint,
        chip=chip, base_sha=base, head_sha=head, binary_sha256=digests[arm],
        workload=profile, concurrency=c, rounds=1, api_key="", pack=pr.DEFAULT_PACK,
        claim=f"Qwen4 UTQ preserves the challenge tokens at concurrency {c}."))

def check(receipt):
    assert receipt["exactness_sha256"] == expected and receipt["control"]["diverged"]
    assert sum(p.get("token_equal", False) for p in receipt["prompts"].values()) == 4
    assert not pr.verify_receipt(receipt, require_speedup=False)[0]

def warm(url):
    pr._stream_chat(url, model, pr.load_pack()[0]["prompts"][0], False)

proc, url = launch("base", 8, 8192)
try:
    warm(url)
    pack(url, "base", "concurrent", 8)
finally:
    close(proc, "discard")

for profile, c, context in [("default", 1, 8192), ("concurrent", 8, 8192), ("prefill", 1, 16384)]:
    records, measurements = [], []
    for index, arm in enumerate(order):
        name = f"{profile}-{index}-{arm}"
        print(name, flush=True)
        proc, url = launch(arm, c, context)
        try:
            warm(url)
            if profile == "prefill":
                prompts = cold.make_prompts(url, source, [4096, 8192], 3, None)
                if not index:
                    reference = prompts
                assert prompts == reference
                rows = []
                for p in prompts:
                    item = dict(name="cold", kind="completion", prompt=p["prompt_ids"])
                    start = datetime.now(timezone.utc).isoformat()
                    result = cold._stream_completion(url, model, item, 16, 0, 1234)
                    row = cold.summary(result)
                    assert row["cached_tokens"] == 0 and row["cache_state"] == "cold"
                    assert row["prompt_tokens"] == p["rows"] and row["complete"] and row["tokens"] == 16
                    ids_sha = pr.sha256_bytes(pr.canonical_json(p["prompt_ids"]))
                    rows.append(dict(started_at_utc=start, trial=p["trial"], nonce=p["nonce"],
                                     prompt_sha256=ids_sha, **row))
                measurements.append(rows)
                save(name + "-cold.json", rows)
            record = pack(url, arm, profile, c)
            save(name + ".json", record)
            records.append(record)
            print(record["rounds"], flush=True)
        finally:
            close(proc, name)
    proof = multi.assemble_rank_groups(records)
    check(proof)
    if profile != "prefill":
        save("perf-receipt" + ("-c8" if c == 8 else "") + ".json", proof)
        print(proof["summary"], flush=True)
        continue
    for n in [4096, 8192]:
        rounds = []
        for i, rows in enumerate(measurements):
            tests = [r for r in rows if r["prompt_tokens"] == n]
            assert len(tests) == 3
            if i:
                for r, ref in zip(tests, rounds[0]["trials"]):
                    assert r["prompt_sha256"] == ref["prompt_sha256"]
                    assert r["token_sha256"] and r["token_sha256"] == ref["token_sha256"]
            ttft = statistics.mean(r["ttft_s"] for r in tests)
            rounds.append(dict(index=i, arm=order[i], started_at_utc=tests[0]["started_at_utc"],
                               agg_tok_s=round(n / ttft, 4), mean_ttft_s=ttft, trials=tests))
        summary = pr._summary(*([r["agg_tok_s"] for r in rounds if r["arm"] == a] for a in ["base", "head"]))
        receipt = {k: proof[k] for k in ["schema", "git", "environment", "generated_at_utc", "order",
                   "control", "prompts", "exactness_sha256", "pack_id", "pack_sha256", "draft_check"]}
        receipt.update(claim=f"Cold {n}-token input throughput measured as input tokens per second to first token.",
                       workload=dict(profile="prefill", context=context, concurrency=1, cold_cache=True,
                                     prompt_tokens=n, reply_tokens=16, temperature=0, seed=1234, trials=3,
                                     source_sha256=pr.sha256_bytes(source.encode()), metric="input_tokens / client_ttft_s",
                                     exactness="Separate challenge pack after cold trials on the same four boots"),
                       rounds=rounds, summary=summary)
        receipt["receipt_sha256"] = pr.receipt_digest(receipt)
        check(receipt)
        save(f"prompt-{n//1024}k-rtx-pro-6000.json", receipt)
        print(n, summary, flush=True)
PY
```

Verify all four files at the receipt commit.

```sh
for file in docs/receipts/qwen4-cuda-utq-kernels-overlap/*.json; do
    python3 -B tools/perf_receipt.py verify "$file" \
        --expect-base "$BASE_SHA" --expect-head "$(git rev-parse HEAD)"
done
```
