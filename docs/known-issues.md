# Known issues

This is the current list of implementation limits and qualification gaps. Release numbers beside measurements identify
the tested version; those results do not qualify later releases. An item leaves the list when a release fixes it and its
release notes identify the change.

## Models

- GLM-5.3 (EXLR8) decodes slowly next to the other models: a one-row round on two M5 Ultras takes about 45 ms. No CUDA
  engine serves it, and only the `home` profile on M5 Ultras has run. Replies past 2,048 tokens, where the sparse indexer
  starts picking keys, have not been compared with a whole-model reference.
- Dory on CUDA with `TF_KV_SHARE=n`: a kept state resumes on a 256-token page edge, so a turn prefills up to 255 more
  tokens than the copy store would. A short resume that also keeps a new state can start 17-23 ms later than the copy
  store's on a GB10 (153 against 130 ms at 3K tokens). Each state's sliding caches take 12 pool pages (168 MiB at two loops).
- Bienenelfe-1 (Kolibri-1) on CUDA with `TF_KV_SHARE=n`: the prompt store keeps whole 512-token pages, so a shared start shorter
  than a page (a chat template's first 45 tokens, say) is not reused, and a prompt is cut at a page boundary. On a GB10,
  cold 2K chat prompts take about 10% longer to the first token than without the store (0.87 against 0.79 s). Decode
  speed and tokens are the same, and prompts with no shared start take the same time.
- Qwen3.5-2B with a JSON schema: on an integer field it wants to write as a decimal, the 2B can keep adding digits until
  `max_tokens`, because the grammar allows no decimal point there. Nemotron writes the same schema correctly.
- Qwen3.8-27B: the drafter's landing counts last for the server's life, so the first greedy code reply after prose lands
  about 5% fewer tokens a round on an M3 Ultra. Its shallower rounds cost less, so decode stays within about 1% of a fresh
  server, even after 40 prose replies. The tokens are the same.
- Qwen3.8-27B on Metal allocates DeltaNet rollback scratch lazily for the verification slots that need it. The bank
  can be resized or released between completed rounds; an idle or newly lone host can release it after the previous
  verification has been kept. A revised physical-memory peak comparison with 1.0.12 remains unmeasured.
- Qwen3.8-27B cold prefill at 64K tokens on RTX 50-series GPUs (sm_120) measures about 2% slower than 1.1.0; 32K and shorter prompts, and GB10, are at parity or faster.
- Flash Next on Metal with explicit --parallel 2 or more ([#1893](https://github.com/ashhart/TensorFold/issues/1893)):
  on an M3 Ultra with the MLX 4-bit checkpoint, in a 12-turn chat of about 15,000 tokens, 8 of the 11 resumed
  turns reused 31 to 350 fewer tokens than the single host, about 0.4 s in all. Replies are the same. On an M5 Ultra
  with the MLX 4-bit checkpoint, two overlapping clients still finish later at `--parallel 2` than at `--parallel 1`
  (47 s against 40 s; 44 s with `--decode-share 0.95`), and so does a 64K prompt beside a reply (21 s against 19 s).
  The default --parallel auto uses the single host.
- The [1.0.12 gfx1151 Qwen receipts](receipts/gfx1151-qwen-833bbfcb/README.md) do not exercise drafted/plain
  comparisons for the 9B and 27B checkpoints, which have no draft head. The 27B cancellation failure was fixed in
  1.1.2 ([#1028](https://github.com/ashhart/TensorFold/pull/1028)), with a
  [separate single-GPU follow-up](receipts/gfx1151-cancel-76aafcf2/README.md). These historical receipts do not qualify
  later releases, other checkpoints or multi-GPU serving.
- Qwen3.8-Flash-Next on a Mac: a turn more than `--keep-warm` seconds after the last request (900 by default) takes
  about 2 s to its first token on an M3 Ultra, even when its prompt is cached, while macOS wires the model again.
- Qwen3.8-Flash-Next on one GB10 reads its n-gram embedding tables (29.8 GiB in the MLX 4-bit MTP checkpoint) from
  the checkpoint files through the page cache, so they compete with the server's own memory. As saved prompt states
  (up to 16 GiB by default) fill, time to first token on a new prompt of about 65,000 tokens rises from 34 s to about
  38 s at 1,536-row passes, and from 27 s to about 32 s at 16,384-row passes, with the tables paging in both. One
  16,384-row run reached 38.9 s. With the prompt cache off, repeats stay within about 1%.
- On a Mac without tensor units (M1 to M4), Flash Next's uniform 6-bit checkpoint decodes different tokens from 1.0.9
  since 1.0.10's faster products. `FZ_M3_LANES=1` keeps the earlier kernels and their tokens.
- @Bizuayeu's regression run on shipped 1.1.0 loaded the whole GLM-5.3-Flash NVFP4 checkpoint on two GB10s at TP=2 in 302.1 s, kept one token hash per prompt across three runs and found a passphrase in 199,307 tokens; scored prompts and more than two ranks were not covered ([#1040](https://github.com/ashhart/TensorFold/issues/1040)).
- DeepSeek-V4.1 CUDA pieces land in this release, but the release CUDA server refuses DeepSeek checkpoints; native Metal
  support remains experimental and requires explicit opt-in.
- Qwen3.8-27B in speed-up mode, two Macs over Thunderbolt: a pair serves one greedy stream, keeps no prompt cache,
  does not learn, and decodes slower than one Mac (4.58 against 14.41 tokens a second at plain greedy decode on the
  contributor's two Macs). `--prompt-cache-gib`, `--learn`, `--vision`, `--parallel` above 1 and `TF_QWEN27_LANES=0`
  with `--drafter` are refused, and a request that samples or carries a grammar is refused by name at the head of
  prefill. Each projection's output rows are computed on the rank that owns them with the whole-K reduction one Mac
  uses, and a `pair_gather` joins the two bf16 halves with no arithmetic between them: pair logits are byte-identical
  to one Mac's on the recorded fixtures.


## HIP builds

- gfx1100 with Ubuntu's clang 21 hipcc fails to compile `affine_dot2_stream_relu2_pair<Dot, 6, 1, 8>` ("branch size
  exceeds simm16"). Build with ROCm 7.13, or pass `-Dhip-relax-branches=true`, which adds
  `-mllvm -amdgpu-s-branch-bits=15` to the gfx1100 code objects. The option is off by default and has not been run on a
  gfx1100 GPU ([#1521](https://github.com/ashhart/TensorFold/issues/1521)).

## Living Weights (`--slide`)

- Living Weights includes CUDA learners, shared retention controls, lesson progress and save/restart work.
  Model, retention and save/restart qualification remains pending.

- Facts about the same subject can overwrite each other, a later fact about the user can disturb an earlier one's
  answers on a GB10, yes-or-no questions about a changed value are unreliable, facts pile up badly past a few dozen, and
  thinking on brings back fewer answers. 1.0.8's release notes have the measurements.
- Learned facts cost decode speed on a Mac. 1.0.9 took back about 8% on an M3 Ultra with two facts; 1.0.8's M5 Ultra
  figures (213 tok/s after ten facts, 248 before any) have not been measured again.
- A rollback is all or nothing: `tensorfold slide rollback` returns the folder to its snapshot, undoing every lesson
  and delete since the first. One fact can be deleted on its own (`DELETE /v1/slide/fact/{id}`), which silences its
  neurons rather than erasing them. A key keeps other clients from teaching, but anyone with the key can teach a wrong
  fact. Teach a copy of the checkpoint folder.
- On file systems without clones, such as ext4, the snapshot is a full copy of the files a lesson can change, 18.5 GB
  for Nemotron 3.5 Lightning, and the rollback copies them back.
- The folder hold that keeps a server and a rollback apart works between TensorFold processes only: other tools that
  write files ignore it.

## Web research (`--cortheon`)

- The instruction filter that removes orders aimed at the model from web text is a heuristic. It reads each line on its
  own, so an order split across a line break is not seen whole, and a page written to steer the model could still
  make it put conversation text into the path of a URL it fetches. [docs/cortheon.md](cortheon.md) says what leaves the
  machine.
