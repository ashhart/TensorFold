# CUDA kernel contract: ERNIE 5.5's paged key lists, DSpark kernels and TFQ v6 A8 experts

ERNIE 5.5's DSA key lists (`ernie5_5/index.cu`, on [the main page](kernel-contract.md)) also take a stream's page
table: the same lists then name each position as its row on the pool's pages (`window.onPages`: its page's id times
the rows a page id steps over, plus its row in the page), checked on shuffled ids none of which is 0 (`ernie5_5-index`'s
third control: the page table ignored).

CUDA also checks ERNIE 5.5's DSpark tap (`ernie5_5/dspark.cu`, `tf_ernie55_dsp_tap`): a row's 4 mHC streams summed
in stream order in fp32, divided by 4 and rounded to bf16 once, as vLLM-ERNIE's `mean(dim=1)` of a tapped layer's
streams. Each output must be within the float64 bound of the streams' mean; gate 4 runs 4096 + a - 4096 + b with a, b
on 2^-4, exact in fp32 in any order and past fp16's and bf16's ulp at 4096 (`ernie5_5-dsp-tap`; two controls: stream
0 alone, and the sum not divided).

CUDA also checks ERNIE 5.5's DSpark pick (`ernie5_5/head.cu`, `tf_ernie55_dsp_pick`): a draft row's head logits plus
its Markov bias in fp32, through MultiMax's unfused steps, the lowest index of the greatest output, and the draft's w1
row of that index for the next row's bias; an output that is not finite sets the fault word and picks 0. The pick, the
fault and the row must be the host's (`ernie5_5/multimax.zig` and an argmax in ascending order) to the byte, over the
release's 201,216-logit vocabulary at rank 256 and the fixture's 2,048 at rank 8, with the greatest output tied at two
indices and reached without its bias at a third (`ernie5_5-dsp-pick`; two controls: ties taken to the higher index, and
the bias not added). It has no sums, so gate 4 has nothing to replay.

CUDA also checks the same pick on two halves of the vocabulary, as two ranks run it (`ernie5_5/head.cu`,
`tf_ernie55_dsp_pick_half` and `tf_ernie55_dsp_join`): each half's greatest output, its lowest index in the half and its
fault into a slot, then the join keeps the lower half's pick unless the upper half's output is greater and copies w1's
row of the pick. Each kernel runs with the other's release kernel, and the pick, the fault and the row must be the
host's whole-vocabulary pick to the byte, over the same two vocabularies, with the greatest output tied twice in the
lower half and once in the upper and reached without its bias at a fourth index (`ernie5_5-dsp-halves`; three
controls: a half's ties taken to its higher index, a half's bias not added, and the join taking a tie to the upper
half). They have no sums, so gate 4 has nothing to replay.

CUDA also checks ERNIE 5.5's target draw (`ernie5_5/head.cu`, `tf_ernie55_draw`): a block a row of a greedy stream's
verify window or first draw (or a rank's half of the row at two ranks), the lowest index of the row's greatest fp32
logit, -0 equal to +0, as the backend's host draw takes it (`Ernie.draw`; a sampled stream still draws on the host from
the fp32 row), and the logit there; a logit that is not finite sets the row's fault word and picks 0. Each row's pick,
fault and logit must be the host's to the byte, over the release's 201,216 logits in windows of 8 rows and 1 and the
fixture's 2,048, with the greatest tied at two indices of each row but the last, whose logits are all below 0 but -0
and then +0 (`ernie5_5-draw`; two controls: ties taken to the higher index, and each row's first logit written for its
pick's). It has no sums, so gate 4 has nothing to replay.

CUDA also checks TFQ v6's A8 MoE prepasses and the batched kernels that read them (`tfq6_moe_dedup.cuh`,
`tfq6_moe_staged.cuh`, `tfq6.cu`), as ERNIE 5.5's A8 experts serve them. Each pair's X is quantized once a projection
ahead of its kernel: `tf_tfq6_moe_prep_x_a8_pf` takes gate's and up's X from the pair's token row, `tf_tfq6_moe_a8_xq`
down's act from its act row, each with the projection's su, the FWHT-128, then a block's int8 codes and fp32 scale. In
bf16 and fp32, at 1 to 1,024 rows at top 10 and 1 to 16 blocks, the codes and scales must be the host's to the byte, in
`tfq6_common.cuh`'s order (the lanes' butterflies, then each lane's four; the maximum by `fmaxf`, which drops a NaN),
so a block holding a NaN gives codes 0 and scale 0 and one holding an infinity codes 0 and an infinite scale.
`tf_tfq6_moe_gu_swiglu_a8_batched` and `tf_tfq6_moe_down_a8_batched` given those regions must give the bytes of the
same kernels quantizing X in their loop (`contract_tfq6_a8.zig`; four controls: up's X quantized with gate's su, down's
act without its su, and each kernel reading its regions left unwritten). None has sums to replay. `tfq6-a8-staged`,
which holds the staged loop to the former one byte for byte, runs among the suites after a full run's gates.
