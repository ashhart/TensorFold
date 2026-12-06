# CUDA kernel contract: ERNIE 5.5's paged key lists and DSpark kernels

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
