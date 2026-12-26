# Model delta packs (`.tfdelta`)

A pack holds the bytes that turn one checkpoint folder into another: the source stays as it is, and the target appears
beside it as a new folder. Tensors the source already has are named by digest and never travel, under any name, file or
offset. A tensor that changed travels as an XOR against its old bytes, and anything new travels whole.

It works on bytes and never reads a weight as a number, so the result is the target file for file, or an error.

`tensorfold delta` is the command over this library: see [Model deltas](../../../../docs/model-deltas.md).

```zig
const tfdelta = @import("formats/tfdelta/root.zig");

// Publisher: `summary.target` is the target's manifest digest.
const summary = try tfdelta.diff(gpa, io, old_dir, new_dir, out_dir, "rev2.tfdelta");

// Receiver: `want` is that digest, from a source it trusts.
var pack = try tfdelta.Pack.open(gpa, io, downloads, "rev2.tfdelta");
defer pack.close(io);
var wrong: []const u8 = "";
const report = try tfdelta.apply(gpa, io, &pack, want, old_dir, models_dir, "model-rev2", &wrong);
```

On `WrongBase`, `wrong` names the first source file at fault; pass `null` to leave it out. `paths` lists a folder's
files and takes the same slot, for a name a pack cannot hold.

`zig build test-tfdelta-host` runs every check without a GPU.

## Checkpoint manifests

A checkpoint is its files: relative paths, sizes and SHA-256 digests. Names starting with `.` are left out. Links to
files are read through, as in a hub snapshot; links to folders are refused. Paths are printable ASCII and portable to
Windows. The manifest digest is the SHA-256 of what `sha256sum` prints for the sorted paths:

```sh
find -L . -type f ! -path '*/.*' | sed 's|^\./||' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 shasum -a 256 | shasum -a 256
```

## How `diff` chooses

Safetensors files, EXL3 checkpoints among them, and GGUF files are cut into the table before the data, the tensors and
the gaps between them. Any other file, and a weight file whose table does not read, is one part.

| Op | Chosen when | Travels |
| --- | --- | --- |
| `copy_exact` | the source holds the same bytes anywhere, compared by SHA-256 | the index entry |
| `xor_rle_patch` | a tensor of that name and element width, or the same file's first part, makes a smaller payload | the coded XOR |
| `add_tensor` | neither | the coded bytes |
| `drop_tensor` | a source tensor's name is gone from the target | the index entry; it writes nothing |

A shorter base counts as zeros past its end, so a grown vocabulary costs its new rows. A changed expert costs that
expert: untouched blocks of a fused tensor take four bytes per MiB.

The pack is written as the hidden file `.<name>.partial`, synced and read back against its own digests before one
rename gives it its name. The same two checkpoints always give the same bytes.

## What `apply` guarantees

1. The header, index and manifests are checked in full before anything is written.
2. Files are built in the hidden folder `.<name>.partial` beside the destination, with about 4 MiB of buffers.
3. Every op checks its payload, then its source bytes, then its result. The finished file is synced, read back and
   compared with the target manifest.
4. One folder rename publishes the checkpoint, and it refuses to replace anything, even an empty folder made meanwhile.
   On any error the partial folder is removed and the destination never appears. NFS and a few other file systems have
   no such rename; there the name is checked just before a plain one.

| Error | Meaning |
| --- | --- |
| `NotDeltaPack`, `UnsupportedPackVersion` | not a version 1 pack |
| `CorruptPack`, `IndexTooLarge` | the pack is damaged, or its index contradicts itself |
| `WrongTarget` | the pack makes another checkpoint than the one asked for |
| `WrongBase` | the source file `wrong` names is missing or resized, or bytes an op reads from it differ |
| `TargetMismatch` | the pack's own digests disagree with what it builds |
| `DestinationExists`, `StagingExists` | the name is taken, or a killed run left its partial output: remove that by hand |

Digests show damage and mix-ups. They do not show who made a pack, so `want` must come from somewhere trusted.
A source that differs only in bytes no op reads still gives the exact target.

## Version 1 layout

All integers are little-endian. The file is the 128-byte header, the payloads and the index, with nothing between or
after them. The pack's id is the SHA-256 of the header, which fixes every other byte.

| Offset | Bytes | Header field |
| --- | --- | --- |
| 0 | 8 | `TFDELTA` and a zero byte |
| 8 | 4 | version, 1 |
| 12 | 4 | reserved, 0 |
| 16 | 8 | payload bytes |
| 24 | 8 | index bytes, at most 256 MiB |
| 32 | 32 | source manifest digest |
| 64 | 32 | target manifest digest |
| 96 | 32 | SHA-256 of the index |

The index starts with three 4-byte counts: source files, target files and ops. The source files follow, then the target
files, each in ascending path order: 8-byte size, 32-byte SHA-256, 2-byte path length, path. Then come the ops:

| Bytes | Op field | In |
| --- | --- | --- |
| 1 | kind: 1 copy, 2 patch, 3 add, 4 drop | every op |
| 1 | role: 1 tensor, 2 header, 3 gap, 4 file | every op |
| 1 | element width: 1, 2, 4 or 8; 0 without a payload | every op |
| 1 | reserved, 0 | every op |
| 8 + 32 | length and SHA-256 of the bytes made, or dropped | every op |
| 4 + 8 | source file number and offset | copy, patch, drop |
| 8 + 32 | base length and SHA-256; the base is never longer than the result | patch |
| 8 + 32 | payload length and SHA-256 | patch, add |
| 2 + n | tensor name, empty in every other role | every op |

Ops fill the target files in order without a gap, and payloads follow each other the same way, so neither position is
stored. Drops come last. Roles and names are for reports; `apply` does not act on them.

A payload is one frame per MiB of result. A frame is a 4-byte word, `body length * 16 + mode`, and its body:

| Mode | Body |
| --- | --- |
| 0 | none: the block is all zeros |
| 1 | the block itself |
| 2 | its byte planes: every element's first byte, then every second byte, and so on |
| 3 | its bit planes: for each byte plane, bit 0 of eight elements per byte, then bit 1, up to bit 7 |

Plane bodies are pairs of counts, zeros then literals, each pair followed by its literal bytes, until the block is
full. Counts are base-128 numbers, low digits first, in as few bytes as hold them. The encoder ends a run of literals
only at four zeros or more. It keeps the shortest mode and, on a tie, the lowest. Sixteen 2-byte elements where only
number 5 changed, by `21 43`, code as:

```text
82 00 00 00  05 01 21  0f 01 43  0a 00
```

## Limits

- Bodies count zeros but have no entropy stage, so a densely retrained tensor may save little.
- `apply` reads and hashes the whole target, so its time follows the disk rather than the download.
- The new folder needs room for the full target, and it shares no blocks with the source.
- A quantized GGUF tensor is compared as plain bytes.
