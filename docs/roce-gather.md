# RoCE all-gather for a group of ranks

One-shot all-gather between DGX Sparks over RoCE: the GPU side of b12x's "RoCEnante" exchange (https://github.com/local-inference-lab/b12x, b12x/comm/roce, Apache License 2.0), written for two ranks and generalised to any world whose ranks all reach each other (two on one cable; two, four or more on a switch; at most `roce.max_world` = 8). The host side (zig/src/cuda/roce.zig) owns a pinned region the GPU and the NICs reach:

```
  recv[slot][peer]       each peer's shard, written by that peer's NIC (2 slots of world - 1 of slot_bytes)
  flag[slot][peer][stripe]  the sequence a peer's NIC writes after that stripe (128 bytes apart)
  send[slot]             this rank's shard, staged here for its NICs (2 slots)
  ctrl                   {seq, nbytes of slot 0, nbytes of slot 1, error seq, missing hca, missing rank, probe tokens}
```

A rank's peers are the other ranks in rank order (rank 2's peers 0, 1, 3 are its peer numbers 0, 1, 2); every rank opens one RC queue pair a peer an HCA, and at world 2 (one peer) every offset and every byte is the two-rank design's.

One launch: (1) every block stages its share of the shard into send[seq & 1]; (2) the last block to stage publishes the slot's size and rings ctrl.seq after a system fence, and the proxy thread RDMA-writes the shard to every peer, each copy on this rank's queue pair toward that peer, and then a flag per stripe on the same queue pair (so a flag never lands before its stripe); (3) one thread a (peer, stripe) waits for that stripe's flag, (world - 1) x stripes of them; (4) every block writes every shard into the output slot of its rank (the layout NCCL's all-gather gives); (5) the last block to finish advances the device epoch, so a CUDA graph replays the exchange with new sequences. A wait past the spin limit poisons the exchange: later launches return at once and the host reports the error, naming the stripe and the rank whose flag never came.

## Host side

Small all-gathers between two ranks as one-shot RDMA writes over RoCE: b12x's "RoCEnante" exchange (https://github.com/local-inference-lab/b12x, b12x/comm/roce, Apache License 2.0), written for two ranks: the kernel (kernels/cuda/roce_gather.cu) stages this rank's shard in pinned host memory and rings a doorbell; a proxy thread here RDMA-writes it to the peer, striped over the HCAs, each stripe followed by its sequence flag on the same queue pair; the kernel waits for the peer's flags and copies both shards out. A decode step's gathers are a few rows of partials. On two GB10s with one ConnectX-7 cable (NCCL 2.30.7, `tf-cuda-test roce-gather`, 2,000 calls back to back) this path took 10.4 us a call at 4 KiB a rank against NCCL's 12.3, 11.6 against 13.5 at 8 KiB, 17.4 against 20.5 at 32 KiB, and 17.4 against 51.5 at 64 KiB. libibverbs is opened at run time (as the driver and NCCL are): without it, or without an active HCA, the caller keeps NCCL.

## Setup and use

`tp_group.Group.openRoce` brings the path up on the group: each rank opens its HCAs and a queue pair a peer an HCA, and what each brings (its region, keys, queue pairs and the largest shard it would send) crosses the group's own NCCL communicator (an all-gather), as does each rank's verdict after connecting. Every rank gets the path or none does. Two ranks ask for it unless `TF_ROCE=0`; three or more ask only with `TF_ROCE=1` on every rank (the GLM start refuses ranks that differ), which also splits the DFlash2 drafter's MLP across them. MiniMax-M3 asks for the gather at two ranks only. Without it a group of three or more runs as before: one small exchange at startup, no probe and no warning. Then a connect probe: every rank RDMA-writes a token to every peer on every stripe and waits for its writes to complete and for every peer's token; a rank with no RDMA path to another (a ring of four without a switch, whose far ranks share no cable) fails this, and every rank keeps NCCL, with one warning naming the rank, rather than a kernel spinning at the first gather. Which HCA carries each peer's stripes follows the rule `fabric/tp`'s wire pairs by too, one copy for both (zig/src/cuda/roce_pair_rule.zig): a rank's k-th HCA on an IPv4 /24 pairs with the peer's k-th on it. On a switch, or two ranks on their cables, that is HCA h to HCA h, a stripe an HCA, as this path always paired them; on a switchless mesh with each cable on its own /24 (three GB10s, each port cabled to a different neighbour, `TF_ROCE_HCA` naming one function of each port) each peer gets the HCA on its cable, one stripe a peer. Every rank needs the same stripes to every peer and every listed HCA in use, and every rank's plan must hold; otherwise every rank keeps the same-numbered pairs, and a fabric those cannot connect keeps NCCL as above. `TF_ROCE_HCA` takes at most two names (`verbs.max_hcas`) and a longer list is refused by name; `NCCL_IB_HCA`, read when it is unset, is NCCL's own and this path keeps its first two. `fabric/tp`'s multirank wire, which a GLM rank borrows with `TF_GLM_ROCE_MULTI=1`, is the other route for per-pair ports. From then on `Group.allGather` sends a gather of up to the smallest rank's cap (512 KiB by default; NemoChonk CUDA `--tp 2` raises its default `TF_ROCE_MAX_KB` cap to `4096` KiB in `zig/src/families/nemochonk/cuda/serve_engine.zig`) this way and leaves larger ones to NCCL; the size alone decides, so every rank always takes the same path. A rank whose buffers are not 16-byte aligned gets `error.Misaligned` instead of falling back alone. Liveness is `tp_watch`'s, as for every group.

### DGX Spark (GB10) dual-HCA ConnectX-7 setup

Each cabled ConnectX-7 port on a DGX Spark (GB10) reaches the chip across two PCIe links and exposes two RDMA devices (`rocep1s0f0` and `roceP2p1s0f0` for port 1). A single device carries roughly 112 Gb/s of the 200 Gb/s link. Assign addresses to both interfaces, list both devices in `NCCL_IB_HCA==rocep1s0f0:1,roceP2p1s0f0:1`, and set `NCCL_IB_ADDR_RANGE` to a subnet covering both when those interfaces carry additional addresses. On two GB10s over one cable, striping channels across both devices cut cold prefill time on 2,048 to 32,768-token prompts by 26.5% to 28.1% (1,147 to 1,469 tokens/s at 8,192 tokens, NCCL 2.32.3) with identical token hashes (see [Flash Next on CUDA](recipes/flash-next-cuda.md#nvidias-nvfp4-checkpoint-on-two-gb10s)).

### Sealed RoCE (`--encrypt-link`)

At two ranks with `--rank-secret` on both hosts, `serve --encrypt-link` forces the sealed RoCE wire (`zig/src/fabric/tp/link_seal.zig`): the proxy seals every send slot with AES-256-GCM into a separate wire region before posting to the NIC, chunks every gather past the slot size, and drops the NCCL fallback for tensor traffic (aborting any collective without a sealed path). Only DeepSeek-V4.1 on CUDA currently seals its ranks' traffic (`zig/src/server/engines.zig`); other engines refuse `--encrypt-link` by name so tensor traffic never crosses in cleartext. See [serve flags](run-guide.md#serve-flags).

A failed exchange writes nothing into the gathered rows. Call `Group.check` after any synchronize whose result reads a gather: it returns the error the GPU or the proxy recorded.

`tf-cuda-test roce-gather <rank> [world]` runs on every rank (NCCL_COMM_ID set; world 2 by default): every size up to the cap and past it against NCCL's all-gather, byte for byte, a captured graph replayed, 3,000 mixed-size calls (16, 32 and 64 KiB a rank with tiny ones between) each against NCCL's rows, then each path's time a call at 4 to 64 KiB. Its last line, `RESULT roce-gather world N rank R: 32 KiB a rank RoCE X us a call (GO at most 25.0), 3000 mixed-size calls, M mismatch(es) (GO 0)`, is the gate a recipe reads before setting `TF_ROCE=1` at four ranks (the test needs it set there). Worlds 2 and 4 are measured (four GB10s behind a switch, 32 KiB a rank: RoCE 22.0 us a call against NCCL's 39.4, byte-equal, 0 mismatches in 3,000 calls); three ranks or more take the gather only with `TF_ROCE=1`, and any other value keeps NCCL.

### All-gather beside prefill compute

Build the same runner for both ranks with `zig build cuda-test-runner -Dnvcc=/path/to/nvcc -Dsm=121 -Doptimize=ReleaseFast`.
Run `zig-out/bin/tf-cuda-test roce-gather-overlap 0` on rank zero and the same binary with rank `1` on its peer.
Use the same `NCCL_COMM_ID`, NIC selection and NCCL version as the existing two-rank test.
Set `TF_ROCE=1` on both hosts and retain the link-selection receipts.

The benchmark checks 4, 16, 32 and 64 KiB shards in rank-ordered, two-way all-gathers.
It runs compute alone, each transport alone and each transport alongside a BF16 64 by 4096 by 4096 projection
with FP32 accumulation and output. There are 64 operations per relevant stream and two measured repetitions,
with reversed arm order after the first repetition. Each all-gather receives distinct seeded shards and each
projection writes a separate output region. The runner compares the complete device outputs against both host
references before printing hashes. Each shape has ten results per rank, and both ranks must have the same
gather hash for that shape. The projection hash is rank-specific and must agree across that rank's compute arms.

Read the host wall interval and both device-stream intervals. A concurrent arm requires intersecting GPU event
windows. Event windows can include scheduler stalls, so compare the whole concurrent arm with the two standalone
arms and report any increased compute time as well as any reduced wall time. Pair rank receipts by shape and
repetition, using the slower rank's wall time for the pair. The measured transport is the serving all-gather path.
A physical NCCL route needs its own transport receipt, and model token parity needs a served test.
