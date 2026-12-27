# Attention rows on SSD, bit for bit: Qwen4-35B-A3B on Apple M5 Pro

2026-12-30. Grades: `served_exactness` and `host_test`. Measured code:

- **The checkpoint tool** (`gate.txt`): source `fab6f79121ee4186ea94994c3647e67839a6e2d8`, this branch with `main`
  `d6f5e625cd` merged in. One later commit changes source files: `d21990a6a1` refuses `--horizon-kv` beside
  `--precog-dir`. The compiler generates the same code for the tool from both (the same LLVM bitcode,
  line numbers left out).
- **The servers** (`served.txt`, `folder.txt`): source `96fdc7569f51fca21c94cca1901b8ccb595b56b0`, before that merge.
  Of this change's own code, one `test` block (`b710d03323`), shorter comments (`194a3cc26b`) and that refusal
  came later.

Baselines: for the tool, `main` at `d6f5e625cd1e3e18f61994b979c77bfd95a1c890`, the one merged in. For the servers and
the tool, `main` at `280db243dda97ab5b34641ae2db30e8b9a73b49c`, the merge base before that.

- **Machine:** Apple M5 Pro, 20 GPU cores, 64 GB, AC power, macOS 27.2.1. One model process at a time.
- **Checkpoint:** the whole `mlx-community/Qwen4-35B-A3B-4bit@8f55c0174eea7d6ee46ccaefdc1b59b219800209`, unchanged.
  `checkpoint.sha256` has the hash of every file.
- **Builds:** Zig 0.17.0, `-Doptimize=ReleaseFast -Dcpu=apple_m1`. Main has no checkpoint tool, so the tool's two
  source files and its build step were added to both checkouts of main, and nothing else.
- **Host tests:** source `d21990a6a1` where no other is named, on an Apple M4 with 32 GB, the same macOS;
  Linux in a virtual machine on it.

## Checkpoint gate: token ids, logits, KL, attention, whole state

`tf-flashnext-horizon` answers the same prompts on the engine without and with `--horizon-kv`: context 16,384, window
12,288, 32 tokens a reply, 248,320 logits a row. It ran in two setups, because without the flag this model reads long
prompts in two ways:

| Setup | Without the flag | With the flag |
| --- | --- | --- |
| n-gram table on SSD (`--ple-on-ssd`) | one part, FSR runtime | one part, FSR runtime |
| n-gram table in memory | two staggered parts, no FSR runtime | one part, FSR runtime |

`gate.txt` has the output of both runs. All 27 checks passed in each:

| Check, with the flag against without it | Rows | Token ids | Logits | Attention, layer 39 | Largest KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| A prompt of 13,312 tokens, read fresh | 32 | 0 differ | 0 differ | 0 differ | 0 |
| The same prompt from a state kept at 12,800 tokens | 32 | 0 differ | 0 differ | 0 differ | 0 |
| Two other conversations from kept states, each alone | 64 | 0 differ | 0 differ | 0 differ | 0 |
| Shared rounds: the one that passes the window in mid-reply | 32 | 0 differ | 0 differ | 0 differ | 0 |
| Shared rounds: the one that starts with 12,256 tokens on SSD | 32 | 0 differ | 0 differ | 0 differ | 0 |
| A write stops partway: the conversation that needed it, up to that round | 17 | 0 differ | 0 differ | 0 differ | 0 |
| A write stops partway: the one beside it, to its end | 32 | 0 differ | 0 differ | 0 differ | 0 |
| Rows lost on SSD between two rounds: both, up to the round that reads them | 16 | 0 differ | 0 differ | 0 differ | 0 |
| Both again after the failed write and the failed read | 64 | 0 differ | 0 differ | 0 differ | 0 |
| Each engine against itself: restored and fresh, shared and alone | 192 | 0 differ | 0 differ | 0 differ | 0 |
| Control: one layer's rows on SSD written again as they were | 32 | | 0 differ | 0 differ | 0 |
| Control: the same rows written as zeros | 32 | | 32 differ | 32 differ | 15.70 |

- The first row of every reply is its prompt's last row, so the step from the prompt to the reply is compared too.
- The attention output of the long prompt's last 512 rows is the same as well.
- After three of the replies the whole state is compared: keys, values and indexer keys of all 10 attention layers with
  the rows on SSD in their places (12,256 or 12,288 tokens from SSD), the states of the 30 recurrent layers, the n-gram
  tail and the last two tokens. 0 of 41 parts differ.
- The conversation whose write stops ends with `HorizonWrite`. Rows lost from the file end the shared round that reads
  them with `HorizonRead`.

**Against main.** The tool prints ten `digest` lines for the engine without the flag: hashes of every row (token id,
logits, attention) of six replies, of the long prompt's attention and of the three whole states. In a checkout of main
it prints the same lines and stops there (`gate-main.txt`):

| Setup | Main `d6f5e625cd`, merged in | Main `280db243dd`, the merge base before |
| --- | --- | --- |
| n-gram table on SSD | 10 of 10 equal the branch's | 10 of 10 equal the branch's |
| n-gram table in memory | 10 of 10 equal the branch's | 10 of 10 equal the branch's |

The ten lines are also the same in both setups. So main, the branch without the flag and the branch with it gave the
same bits, whichever way main reads the prompt.

**The default window.** A longer run, with `--context 65536`, the default window of 32,768 tokens and a prompt of
49,152 tokens, passed the same 27 checks: 0 of 321 rows differ. Its output is in `gate.txt` too. It ran on the branch
only, with the n-gram table on SSD.

**A fault this gate found.** It first ran on an earlier commit, `7397964ed0`, on an Apple M4 with copies of this
checkpoint that were cut down to fit in 32 GB. Two of its three setups printed the digests of main and then ended with
`HorizonUnlink`, because the server had given up a good clone of its own file. It logged `the clone made as
horizon-81619-5.kv was given up (another file has its name, or it was changed)`. When a file shares its data with an
earlier clone, `fclonefileat` can give the file itself a new data ID: APFS stores the unused room between its layers,
and that counts as a change. The clone gets the new ID, and the check knew only the one from before the call.
`96fdc7569f` fixes that. Its host test noticed a missing fix only when APFS stored that room during
the call; since `b710d03323` the test changes the file in the call itself, and fails without the fix every time.

## Served replies

`serve.py tokens` serves the checkpoint three times: main at `280db243dd`, the branch without the flag, and the branch
with `--horizon-kv` and a window of 12,288 tokens, all with `--context 16384 --parallel 2 --prompt-cache-gib 0.8`. All
three run with `TENSORFOLD_MEMORY_PRESSURE=0`: a server that finds its Mac short of memory saves no prompt states, and
then nothing would be restored. Every request of this part is greedy. `served.txt` has the token hash of every reply,
with the n-gram table on SSD and in memory.

| Prompt | Replies | Table on SSD | Table in memory | From the prompt cache: main, flag off, flag on |
| --- | ---: | --- | --- | --- |
| 13,312 random ids, read fresh each time | 3 | `3104ec5abbf77628` | `3104ec5abbf77628` | 0, 0, 0 |
| A chat past the window: alone, without drafts, one and two at once | 6 | `758deefa02dc68f5` | `758deefa02dc68f5` | 13,267, 13,267, 13,267 |
| A chat whose reply passes the window: the same | 4 | `8c20a5d5f62942cd` | `8c20a5d5f62942cd` | 8,192, 8,192, 8,192; 12,189, 12,189, 12,189 |
| A short raw prompt, three times | 3 | `c45e0dd33ae0838d` | `c45e0dd33ae0838d` | 0, 0, 0 |
| A short chat, three times | 3 | `da8f4bc25cabd460` | `da8f4bc25cabd460` | 0, 0, 0 |

19 replies an arm; Table on SSD: PASS: 0 failed; Table in memory: PASS: 0 failed

| | Table on SSD, main | Table on SSD, flag off | Table on SSD, flag on | Table in memory, main | Table in memory, flag off | Table in memory, flag on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three cold reads, s to the first token | 9.6, 10.1, 10.0 | 9.1, 9.5, 9.5 | 8.9, 9.1, 9.2 | 6.1, 6.4, 6.5 | 5.9, 6.1, 6.2 | 5.9, 6.2, 6.3 |
| Long replies one at a time, tok/s | 74.7 | 81.3 | 191.5 | 85.3 | 83.0 | 194.2 |
| Long replies two at a time, tok/s each | 104.4 | 108.6 | 87.1 | 110.8 | 107.4 | 86.0 |
| Short raw reply, tok/s | 81.4 | 84.5 | 79.1 | 89.5 | 88.5 | 82.0 |
| Short chat reply, tok/s | 81.6 | 84.1 | 79.2 | 90.1 | 89.6 | 82.4 |
| Peak GPU memory, GB | 27.13 | 27.13 | 26.82 | 42.03 | 42.03 | 38.34 |

Without the flag the branch does what main does. With it, replies are written more slowly: short ones by 3 to 9%, two
long ones at a time by 17 to 22% each. A long reply that is alone and repeats its prompt is faster, because with the
flag a lone request drafts copies too, which main does only when two or more run. Every arm ran once and main ran first,
so this is what to expect and no speed claim.

**Drawn replies.** `serve.py sampled` asks the same three servers, now with `--prompt-cache-gib 4` and the n-gram
table on SSD, for replies of 200 tokens drawn with temperature 0.8, top-p 0.95 and a fixed seed. Each prompt is
asked twice, then the first two are served at once:

| Prompt | Token hash, all three servers | From the prompt cache: main, flag off, flag on; asked again |
| --- | --- | --- |
| A chat past the window | `0e53afae339dd470` | 0, 0, 0; 13,272, 13,272, 13,272 |
| A chat whose reply passes the window | `9541c34ed9c5618b` | 8,192, 8,192, 8,192; 12,192, 12,192, 12,192 |
| The next turn of the first chat | `fdae7788365976c5` | 13,272, 13,272, 13,272 |
| A fork: the first chat's lines with another question | `3ce96ad466496d10` | 8,192, 8,192, 8,192; 13,269, 13,269, 13,269 |
| A short chat | `91e9a76429bc3a81` | 0, 0, 0 |

Two at once give the hashes of each alone, and another seed gives another reply.

**A chat of 260,322 tokens.** `serve.py long` serves main and the branch with `--context 262144 --parallel 2
--prompt-cache-gib 4`:

| `--context 262144`, default window, table on SSD | Main | `--horizon-kv` |
| --- | ---: | ---: |
| Token hash: read fresh, asked again and beside a short chat | `a65ca13ce42cc346` | `a65ca13ce42cc346` |
| Token hash of the short chat | `bff69f717af1add5` | `bff69f717af1add5` |
| Tokens from the prompt cache when asked again | 180,224 | 260,317 |
| Time to the first token, read fresh | 153.5 s | 151.7 s |
| Time to the first token, asked again | 53.7 s | 0.2 s |
| Writing speed, read fresh | 75.7 tok/s | 54.9 tok/s |
| Writing speed, asked again | 76.7 tok/s | 44.5 tok/s |
| Peak GPU memory | 44.40 GB | 34.68 GB |
| Writing speed side by side, long and short reply | 60.6 and 54.5 tok/s | 39.8 and 37.5 tok/s |

With the flag this chat's reply is written 27 to 42% more slowly. Side by side, main writes the short reply while it
still reads the long prompt; with the flag both replies are written at once.

Main's log says that the whole state of this chat, 6,528 MiB, passes the 4 GiB of its prompt cache, so it keeps an
earlier one.

## The folder breaks while the server answers

`serve.py names` and `serve.py full` run the branch only. Raw output: `folder.txt`.

| What happens | What the server does |
| --- | --- |
| `chflags uappnd` on the folder: files can be made, names can't be deleted | The prompt is read again, same token hash. One file kept its name; each is empty and logged |
| `SIGKILL` in the middle of a reply | 3 files were open; none has a name afterwards |
| Next start, with what the first row left, a `notes.txt` and a foreign file with a server's name in the folder | Deletes and logs its own. The other two stay byte for byte, the second with a warning. Same reply |
| Start with a link in the folder's place, a folder others may write in, or one whose names can't be deleted | Refused, with the reason |
| A 600 MB APFS volume fills under two conversations | The one that needs room ends with `HorizonWrite`, the one beside it goes on and keeps its token hash; with room again the first reply is the same as before |

## Host tests

| Step | Passed | Skipped | Failed |
| --- | --- | --- | --- |
| `test-flashnext-horizon-host` | 149 | 0 | 0 |
| `test-fsr-cli-host` | 9 | 0 | 0 |
| `test-flashnext-scheduling-host` | 93 | 0 | 0 |
| `test-flashnext-load-context-host` | 120 | 0 | 0 |
| `test-flashnext-load-admission` | 277 | 2 | 1 |
| `test-flashnext-batch-host` | 102 | 0 | 0 |
| `test-flashnext-buffer-plan-host` | 112 | 0 | 0 |
| `test-flashnext-memory-host` | 33 | 0 | 0 |
| `test-flashnext-single-session-host` | 104 | 0 | 0 |
| `test-flashnext-cancel-host` | 1 | 0 | 0 |
| `test-flashnext-host` | 436 | 2 | 1 |
| `test-lanes-host` | 887 | 1 | 0 |
| Together | 2,323 | 5 | 2 |

The two failures are one test of `main` in two programs, `Darwin invalidates only non-kept UBC pages of a live shared
mapping` in `checkpoint_file_cache.zig`. It crashes on `main` alone too (`8d35708f9e`; `SIGBUS` and `SIGABRT`, macOS
27.2.1), and this change doesn't touch the file.

`test-confidential-host` last ran on `194a3cc26b` merged with an earlier `main`, `69ee40a124`: 124 passed, 5 skipped.

The whole macOS suite, `zig build test -Dcpu=apple_m1`, last ran on an earlier version of these commits: 36,682 passed,
288 skipped, 10 failed or crashed. The same ten do so on the merge base on this Mac, and none is in a file this change
touches.

What no host test can prove: the release of the files when a round's commands fail, a mark that the file system refuses,
the second look at a clone's data once its name is gone, the warning when the folder can't be listed, the open flags
that keep a start from following a link or waiting on a pipe, the refusal of a round whose rows were not gathered
(`HorizonOutOfStep`), and what keeps the file calls out of a Windows build.

Linux: Ubuntu 24.04 on aarch64 in a virtual machine (CI is x86_64), on the merge of `7397964ed0` with `main`
`69ee40a124`. The steps above without `test-flashnext-host`, which is made only on Macs, but with
`test-confidential-host` give 660 passed and 15 skipped; CI's own Linux command 3,144 passed and 42 skipped, not
counting programs that an earlier run there had passed and that came from Zig's cache; CI's `pytest` 2,591 passed and
324 skipped. The commits after `7397964ed0` change one check for clones, which only macOS makes, with its tests, shorten
comments, bring in newer commits of `main` and add one refusal. The spill tests of `d21990a6a1` compile for x86_64 and
aarch64 Linux.

Windows: at `96fdc7569f`, before `main` was merged in, 21 build steps compile with the build's host set to
`x86_64-windows-gnu`, among them the merged Flash Next test program, which did not on `1aa51986ab`. They were not run:
there was no Windows machine.

## Not covered

- Logits past a context of 65,536 tokens. At 262,144 tokens the token ids of served replies are compared.
- The servers did not run again after `main` was merged in. The checkpoint tool did.
- Attention outputs of the layers before the last one are not compared by themselves. A difference there would be in the
  last layer's output, the logits and the later layers' rows, and all of these are compared.
- The tool drives shared rounds in both engines. Without the flag a server answers a lone request in rounds of its own;
  that path is compared by the token ids of the served replies, as the API has no logits for this model.
- CUDA, HIP, XPU and CPU refuse the flag; that is tested on the options, not on such machines.

## Reproduction

```sh
r=docs/receipts/flashnext-horizon-kv
zig build native-runtime tf-flashnext-horizon -Dcpu=apple_m1 -Doptimize=ReleaseFast
mkdir -m 700 /tmp/horizon
tool=zig-out/bin/tf-flashnext-horizon
$tool MODEL /tmp/horizon --ple-on-ssd; $tool MODEL /tmp/horizon
$tool MODEL /tmp/horizon --context 65536 --window 32768 --prompt 49152 --ple-on-ssd

# In a checkout of main: add the tool, build and run the same, then compare the lines that start with "digest".
git -C BRANCH diff d6f5e625cd HEAD -- zig/build/metal_server.zig zig/tests/flashnext_horizon.zig \
  zig/tests/flashnext_horizon_compare.zig | git apply

main=MAIN/zig-out/native/bin/tensorfold-native head=zig-out/native/bin/tensorfold-native
for part in tokens sampled long names full; do python3 $r/serve.py $part $main $head MODEL OUT; done
python3 $r/serve.py tokens $main $head MODEL OUT_MEMORY --table-in-memory
```
