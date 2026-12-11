# Qualifying split-grid drafter attention

`dattn` remains the served DFlash2 attention kernel. The candidate in `drafter_attention.cl` splits
independent query/key score calculations over a third grid dimension, then replays the scores in the original
key order. Each score uses the same eight products per lane and subgroup reduction as `dattn`.
The softmax and value recurrence keep the original sequence of operations.

An ordered merge of partial attention sums is insufficient for bit identity: the host test includes an
integer-valued cancellation fixture where even a deterministic two-part sum changes the result.
Score staging avoids that reordered value sum, at the cost of another launch and score scratch.
No throughput benefit is established by that argument.

```sh
zig build test-drafter-attention-xpu-host compile-drafter-attention-xpu-host
```

The first step checks windows, ring boundaries, the cancellation control and arbitrary score-producer order.
The second compiles the actual device runner without loading images or opening a card.

On an Arc Pro B70 with Level Zero and ocloc provisioned:

```sh
zig build xpu-drafter-attention-contract
zig-out/bin/tf-xpu-drafter-attention
```

Alternatively, supply an already compiled native candidate image using `-Dxpu-drafter-image=IMAGE`.
The runner compares all output bytes against the served kernel on 24 cells, five repeats per cell,
and requires all 24 dropped-key controls to fail comparison. It checks input bytes and allocation guards.
Rows are 1, 2, 4 and 16; positions are 0, 31, 2047, 2080, 8192 and 32768.
This standalone comparison covers one block and finite BF16 inputs. It is not the complete five-gate contract.

Before dispatching the candidate in serving, add its full independent FP64/nonfinite/accumulation gates,
record compiler resource usage, qualify batched ROWS/PTRS metadata and collect an Arc Pro B70 byte receipt.
Then measure dependent attention and served drafted decode on identical 8K, 16K and 32K prompts, checkpoint,
seed and settings. Token arrays and teacher-forced logit bytes must equal main before interpreting timings.
Alternate baseline/candidate runs and retain a `tf-receipt-v1` performance receipt.
The candidate is not selected by the runtime and no speedup is claimed.
