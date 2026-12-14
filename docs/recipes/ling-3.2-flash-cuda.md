# Ling-3.2-flash on CUDA

Native CUDA serving of inclusionAI's Ling-3.2-flash from a TFQ6 pack, on one GB10 or two at TP=2. The MTP layer the
checkpoint ships drafts two tokens a round by default.

Settings: TFQ6 pack, bf16 latent cache, `--mtp-drafts 2`, `--mtp-window 8192`.

| Setup | Flags | Context |
| --- | --- | --- |
| One GB10 | `--context 262144` | the native 262,144 positions |
| Two GB10s | `--tp 2 --context 262144` | the native 262,144 positions |
| Two GB10s, 1M | `--tp 2 --rope-yarn 4 --context 1048576` | YaRN to 1,048,576, the cache split over both ranks |

- `--rope-yarn 4` turns on YaRN at the model card's factor. Without it a context past 262,144 is refused, so a longer
  `--context` alone never changes a reply.
- Past 262,144 positions at TP=2 each rank holds every other 512-key chunk of the latent cache, which is what lets
  1M fit in bf16.
- `--mtp-window` sets how many of the newest keys the MTP layer reads; 0 reads them all.
- `--mtp-drafts 0` turns drafting off.
- With many agents, `--parallel 8 --decode-share 0.5` keeps replies moving while a long prompt fills. Each
  conversation's cache stays in its slot between turns, so a returning agent reads no rows again.
- For long prompts set `TF_LING_MLA_FAST=1`. A 128K prompt then reads at about 430 tokens a second, against
  about 175 with the default kernels. It changes the sums, so replies differ from the default's.
- With the bf16 cache, two GB10s fit eight streams at `--parallel 8 --context 65536`, not at 131072.
