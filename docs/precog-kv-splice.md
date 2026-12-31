# Request-Local External BF16 State Splice & Capture (`PCKV v1`) for Flash Next

TensorFold's single-Mac Flash Next Metal backend (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`) exposes an opt-in, default-off, request-local, bit-exact BF16 state splice and capture seam on `/v1/chat/completions`.

## Operator Opt-In & Security Boundaries

- **Explicit server opt-in:** Disabled by default. Start `tensorfold serve` with `--precog-dir DIR` to enable request-local splice/capture confined to a single operator-chosen directory. Startup verifies that `DIR` exists and opens as an accessible directory.
- **Engine & mode gating:** Supported only on single-Mac Flash Next Metal engines (`--tp 1`, no `--speed-up`, no external `--drafter`, no `--horizon-kv`). Passing `--precog-dir` to unsupported engines is refused at startup; sending `precog_*` fields when disabled or unsupported returns HTTP `400`.
- **Text-only requests:** Requests with image, video, or audio inputs are refused with HTTP `400` (`PrecogUnsupportedMedia`), because external splice resumes past prefill before vision-tower rows are bound.
- **Single-tenant only:** `--precog-dir` is one flat namespace shared by every caller. Splice and capture basenames are not scoped to an API key, so with several keys one key can splice state another key captured (and so read that prompt's context) or overwrite it. Enable it only on a server that serves a single tenant; do not enable it on a multi-tenant, multi-key server.
- **Confidential & witness exclusion:** `--precog-dir` is refused under `--confidential` and excluded from `--execution-witness`.
- **Basename-only confinement & safe POSIX opens:** Request fields accept basename-only filenames (rejecting `/`, `\`, `..`, `.`, NULs, and names > 255 bytes). Files are opened relative to `--precog-dir` via `openat` with `O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK`, verified as regular files (`S_ISREG`) via `fstat`/`statx`, and truncated via `ftruncate` only after verification. Captures may overwrite existing regular files inside `--precog-dir`; symlinks, FIFOs, and directories are refused without modification.
- **No shared prompt-cache pollution:** Spliced and captured requests skip shared prompt-cache keeps across both single-lane (`flashnext_host.zig`) and multi-lane batch (`lane_stream.zig` / `lane_host_reply_keep.zig` / `lane_job.zig`) paths.
- **Batch splice prefix note:** On the multi-lane batch path, `[0, begin)` prefills synchronously inside `prefill_metal.begin`; keep `begin` small (e.g. `0` or a short system prefix) when sharing a multi-lane server.

## Strict Exactness & Refusal Contract

- **Complete state required:** `applySplice` and `captureAtMark` require the exact model flag set `FLAG_DELTANET | FLAG_PLE_CIN | (FLAG_MTP if has_mtp else 0)`. Unknown flag bits (`PrecogBadFlags`) and partial/inexact flag combinations (`PrecogInexactFlags`) are refused.
- **Validate before mutating:** `applySplice` checks header magic/version, zero reserved words, exact flags, all 8 model-shape identity fields, span bounds, and exact `fstat`/`statx` total file size before touching any Metal session buffer, and resets the session (`errdefer m.reset()`) on any I/O error.
- **Consistent errors across paths:** Out-of-range capture spans (`begin + cnt >= prompt.len`), `mcdma_handoff` conflicts, tensor-parallel serving (`PrecogUnsupportedTP`), and capture write errors fail the request consistently on both single-lane and batch paths.

## Binary Layout (`PCKV v1`)

64-byte little-endian header (`Header`, 16 × `u32`) followed by contiguous payloads with no trailing bytes:

| Offset | Type | Field | Description |
| ---: | --- | --- | --- |
| `0` | `u32` | `magic` | `0x564B4350` (`"PCKV"`) |
| `4` | `u32` | `version` | `1` |
| `8` | `u32` | `begin` | Prompt token offset where the spliced span starts |
| `12` | `u32` | `cnt_map` | Number of spliced token rows (`[begin, begin + cnt_map)`) |
| `16` | `u32` | `n_qsa` | Full-attention QSA layers plus `1` if `FLAG_MTP` is set |
| `20` | `u32` | `flags` | Bitmask: `0x1 = FLAG_DELTANET`, `0x2 = FLAG_PLE_CIN`, `0x4 = FLAG_MTP` |
| `24` | `u32` | `layers` | Total model layers (`sh.layers`) |
| `28` | `u32` | `full_interval` | Full-attention interval (`sh.full_interval`) |
| `32` | `u32` | `kv_heads` | Attention KV head count (`sh.kv_heads`) |
| `36` | `u32` | `head_dim` | Attention head dimension (`sh.head_dim`) |
| `40` | `u32` | `index_kv_dim` | Raw indexer row width (`sh.index_kv_heads * sh.index_dim`) |
| `44` | `u32` | `wide` | Wide residual width (`sh.wide()`) |
| `48` | `u32` | `cs_row_bytes` | DeltaNet conv state row size in bytes (`sh.csRowBytes()`) |
| `52` | `u32` | `so_row_bytes` | DeltaNet recurrent state row size in bytes (`sh.soRowBytes()`) |
| `56` | `u32[2]` | `reserved` | Must be zero (`0, 0`) |

Payload order (head-major KV matching Metal session buffers):
1. For each full-attention QSA layer (in model layer order):
   - `K`: BF16 `[kv_heads][cnt_map][head_dim]` (`kv_heads * cnt_map * head_dim * 2` bytes)
   - `V`: BF16 `[kv_heads][cnt_map][head_dim]` (`kv_heads * cnt_map * head_dim * 2` bytes)
   - `Idx`: BF16 `[cnt_map][index_kv_dim]` (`cnt_map * index_kv_dim * 2` bytes)
2. If `FLAG_MTP` (`m.has_mtp == true`): MTP layer `K`, `V`, `Idx` in the same head-major layout.
3. DeltaNet state (`FLAG_DELTANET`, required): for each linear layer in model order, `cs` row (`cs_row_bytes`) followed by `so` row (`so_row_bytes`).
4. PLE tail (`FLAG_PLE_CIN`, required): BF16 `PLE_TAIL * wide * 2` bytes.

## Request Parameters (`/v1/chat/completions`)

All fields are optional and default-off; wrong types, out-of-range integers (`> u32::max`), invalid basenames, or unsupported combinations return HTTP `400`:

- `precog_splice_path` (`string`): Basename of a `PCKV v1` file inside `--precog-dir` to splice into `[begin, begin + cnt_map)`. Tokens `[0, begin)` and `[begin + cnt_map, prompt.len)` prefill natively.
- `precog_capture_path` (`string`): Basename inside `--precog-dir` to write exact native state at `begin + cnt`.
- `precog_capture_begin` (`u32`, optional, default `0`): Start token offset for capture.
- `precog_capture_cnt` (`u32`, required with `precog_capture_path`, `>= 1`): Token span length; requires `begin + cnt < prompt.len`.
- `precog_capture_flags` (`u32`, optional): Exact state flag mask; defaults to the model's required exact flag set when omitted.
