# Attention rows on SSD: Qwen4-35B-A3B on Metal

`--horizon-kv DIR` keeps the newest attention keys and values in memory and the older ones in a file on SSD. Replies stay the same token for token: rows are stored as the BF16 bytes the GPU wrote and read back bit for bit.

```sh
mkdir -p -m 700 ~/.cache/tensorfold/horizon
tensorfold serve CHECKPOINT --context 200000 --parallel 2 --horizon-kv ~/.cache/tensorfold/horizon
```

`--horizon-window TOKENS` sets how many tokens stay in memory at most: 32768 unless given, a multiple of 4, 12288 or more. Without `--horizon-kv` nothing changes.

The flag needs `--parallel 2` or more; `--parallel auto`, the default, is refused. It pages only when a conversation has more room than the window. The server adds 32 tokens to `--context` and rounds up to a multiple of 4, so with the default window it pages from `--context 32737` on. Up to `--context 32736` it logs that the folder is not used, neither opens nor checks it, and serves as without the flag.

## How it works

Qwen4-35B-A3B has 10 full-attention layers. In each one the model's indexer picks at most 2,051 token ids for a row, and attention uses the keys and values of those ids only.

1. When the next tokens would not fit in the window, its rows go to the conversation's file in blocks of 4 tokens, all whole blocks at once; up to 3 tokens stay. So the window is the most that is in memory, not what always is.
2. After the indexer has picked, the blocks of the picked rows, before and in the window, are copied into one stage buffer at their own positions. A read goes through gaps of up to two blocks.
3. The unchanged attention kernels read the stage with the unchanged ids.

The indexer's own keys stay in memory. Every slot has a file from the start, with a length but no data in it; a conversation that never passes the window writes nothing there. A saved prompt state holds a copy of the window's rows and, when older rows were on SSD, an APFS clone of the file, which shares its storage. When a conversation ends or is cancelled, the slot empties its file, or closes it and makes a new one when it can't be emptied; when that fails too, the slot has no file until the next try and serves a conversation only up to its window. Saved states keep their own clones until dropped. With the flag a request that is alone runs in the shared rounds too.

## What stays in the folder

Each file loses its name right after it is created or cloned, so its storage goes with the conversation or the server, also after a crash. A name can stay behind when the server dies in the short moment between making a name and deleting it, when the folder lets the server make files but not delete them, or when another program moves, links or replaces a file in that moment.

**A clone is checked before it is used.** The server takes a clone only when APFS reports the same data ID for it as for the file it was made from. From macOS 14 on, where the system also counts the files that hold this data, it refuses a clone when there are more of them than its own clone explains. What fails this check is not read, emptied or deleted. The server checks once more before it uses the clone, when the name may already be gone. Either failure ends the step with `HorizonUnlink`, and the log names the file and says that attention rows may still be in the folder.

**When a name can't be deleted,** the step fails with `HorizonUnlink` too, and the log names the file and the reason. A new file holds no rows yet. A clone does, so the server empties it first; when it can't, the log says that the file still holds attention rows, and it has to be deleted by hand. The name can be another program's file by then, so make sure first that the file is the server's: `xattr FILE` lists the mark described below. A start that fails this way is refused, a prompt state that was to be saved is not kept (a later turn reads those tokens again), and a prompt that was to be restored is read again.

**A start clears what a killed server left.** The server marks its files with an extended attribute, `dev.tensorfold.horizon-kv`, that holds the file's length and time of change. A start deletes a `horizon-<pid>-<n>.kv` file whose process is gone when it has the mark and still has that length and time, or is empty, and logs each one. It never writes to a file it finds, and leaves any other as it is: one without the mark, changed since, with a second name, or that can't be opened or deleted stays, with a warning that names it and the reason. A file whose process number is in use again stays until a later start, and one moved to another name is not looked at. When the folder can't be read to its end, the log says only that.

These names and the mark are the server's: don't reuse, edit or copy these files. The server can't notice everything that other programs do here. A copy of a clone that was changed since keeps rows, and the log says nothing. A program that has a file open for writing can change it at any time, and between the last look at a name and its deletion another file could be put there. So give the server a folder of its own and keep other programs out of it.

## Memory

| One conversation of 200,000 tokens | Every row in memory | `--horizon-kv`, window 32,768 |
| --- | --- | --- |
| Keys and values | 4.10 GB | 0.67 GB |
| Stage | none | 0.41 GB |
| Indexer keys | 0.64 GB | 0.64 GB |
| Total | 4.74 GB | 1.72 GB |

These are allocation sizes, not measurements. The stage takes 2,048 bytes for every token of `--context`, so the flag saves memory only when the context is more than 10/9 of the window: about 36,400 tokens with the default one. Just above the window it takes more: 63 MB a conversation at `--context 32968`. On SSD the file takes 20,480 bytes a token: up to 4.1 GB for this conversation. APFS can store the unused room between the layers too, so count up to 20,480 bytes for every token of `--context`. Clones share that storage.

## Limits

- Metal and Qwen4-35B-A3B without an MTP head only; another checkpoint is refused as soon as it would page.
- Refused by name, also when the context fits in the window: less than `--parallel 2`, `--speed-up`, `--drafter` (unless `--no-drafts`), `--vision`, `--learn`, `--learn-conversations`, `--prompt-cache-disk`, `--spill-gib` above 0, `--precog-dir`, `--auto-fit` and `--confidential`. The setting `FLASHNEXT_SLOT_CONTEXTS` is refused only when the server pages. This model refuses `--ssd-experts`, `--fsr-route-trace` and the setting `TF_FLASHNEXT_TP` (answered as `--speed-up`) with or without the flag.
- It serves through shared rounds, so at least two conversations must fit in memory; otherwise the start is refused.
- The folder must be on an APFS volume; another file system is refused. When the server opens the engine it writes, clones and reads back a test block before loading weights into memory; a cold weight-pack build can run before this check.
- The folder must belong to the user who runs the server, and nobody else may write in it (`chmod go-w DIR`). Only the owner and the mode are checked, not access control lists. A link in the folder's place is refused; links earlier in the path are followed, and the folder they lead to is the one checked and used.
- A full disk or a failed write ends only the request that needed the room, with `HorizonWrite`; the server and its other conversations go on.
- A failed read of a prompt ends that prompt alone, with `HorizonRead`. In a shared round it ends every reply being written, a paused one too, and no prompt that is still being read.
- Conversations do not outlive the server.

## Checked bit for bit

`tf-flashnext-horizon` answers the same prompts without and with the flag and compares every row of every reply, the first one included: the token id, the bits of all 248,320 logits, their KL divergence and the last attention layer's output. After three of the replies it also compares the whole state: every attention layer's keys, values and indexer keys, with the rows on SSD in their places, the recurrent and n-gram states and the last two tokens. It covers:

- a prompt longer than the window, read fresh and restored from a saved state, in each engine against itself as well;
- two conversations, each alone and both in shared rounds of which one crosses the window in the middle of its reply;
- a write stopped partway by a file size limit in a shared round: the reply that needed the room equals the other engine's up to that round, and the one beside it to its end;
- rows that are lost on SSD between two shared rounds: the next round fails, and both replies equal the other engine's up to it; then both once more, whole;
- the check itself: rows on SSD written again as they were must change nothing, and the same rows as zeros must change the logits and the attention output of every row, with a KL divergence above 0 for at least one. The tokens may stay the same.

```sh
zig build tf-flashnext-horizon -Doptimize=ReleaseFast
mkdir -p -m 700 /tmp/horizon
zig-out/bin/tf-flashnext-horizon MODEL_DIR /tmp/horizon --ple-on-ssd
```

It prints one line for each check and exits 1 when one fails. It loads the checkpoint twice, one after the other, and needs the GPU to itself. Its `digest` lines are the first 64 bits of hashes of what the engine without the flag gave. The tool also builds in a tree that has no `--horizon-kv`, prints the same lines there and stops, so `diff` shows whether two revisions give the same bits; that is a quick comparison, while with the flag every bit is compared. One run covers one tree and one place of the n-gram table: run it with and without `--ple-on-ssd`, and in the tree to compare with, for all of them. `zig build test-flashnext-horizon-host` checks the same paging without a GPU or a checkpoint.

On an Apple M5 Pro with 64 GB, revision `fab6f79121` passed all 27 checks with the whole 4-bit checkpoint, with the n-gram table on SSD and in memory. `main`, at the revision merged into it and at an earlier one, gave the same digests. The raw output, the served replies and the tests with a broken and a full folder are in the [receipt](../receipts/flashnext-horizon-kv/README.md).

## Speed and memory

Apple M5 Pro, 64 GB, the whole `mlx-community/Qwen4-35B-A3B-4bit`, revision `96fdc7569f` and `main` at its merge base, one run each. A chat of 260,322 tokens with `--parallel 2 --prompt-cache-gib 4 --ple-on-ssd`:

| `--context 262144`, default window | Main | `--horizon-kv` |
| --- | ---: | ---: |
| Token hash: read fresh, asked again and beside a short chat | `a65ca13ce42cc346` | `a65ca13ce42cc346` |
| Token hash of the short chat | `bff69f717af1add5` | `bff69f717af1add5` |
| Tokens from the prompt cache when asked again | 180,224 | 260,317 |
| Time to the first token, read fresh | 153.5 s | 151.7 s |
| Time to the first token, asked again | 53.7 s | 0.2 s |
| Writing speed, read fresh | 75.7 tok/s | 54.9 tok/s |
| Writing speed, asked again | 76.7 tok/s | 44.5 tok/s |
| Peak GPU memory | 44.40 GB | 34.68 GB |

Replies are mostly written more slowly with the flag: 27 to 42% in this chat. With a window of 12,288 tokens in a context of 16,384, short ones ran 3 to 9% slower than on `main` and two long ones at once 17 to 22% each. A long reply that was alone and repeated its prompt ran faster, because with the flag a request that is alone drafts copies too.

## Not measured yet

Logits past a context of 65,536 tokens: at 262,144 only the token ids of served replies were compared. No speedup is claimed.
