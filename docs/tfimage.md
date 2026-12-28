# Model images

A model image is one file, `model.tfimage`, that holds a checkpoint and what each chip needs to run it.
This page specifies version 1 of the format. The code is in `zig/src/formats/tfimage/`.

## Commands

Build, inspect, verify, and serve `.tfimage` checkpoints directly from `tensorfold`:

```sh
tensorfold image build <model_dir|file.gguf> -o <out.tfimage> [--sign-key <key>] [--json]
tensorfold image inspect <file.tfimage> [--json]
tensorfold image verify <file.tfimage> [--pubkey <key>] [--json]
tensorfold serve <file.tfimage> [--image-pubkey <key>] [serve flags]
```

- `image build` packs weights, config, and tokenizer files byte for byte into a verified `.tfimage`, signs its ID when `--sign-key` is given (32/64 raw bytes or 64/128 hex chars), and verifies every payload leaf back before returning `0`.
- `image inspect` validates the header, image ID, section table, padding, Merkle roots, signature block, and canonical manifest, printing a text or `--json` summary.
- `image verify` performs full fail-closed Merkle verification across every payload leaf (`verifyAll`) and checks the Ed25519 signature against `--pubkey` (64 hex chars or a key file) when provided, exiting `0` only on an exact pass.
- `serve <file.tfimage>` verifies the entire image (and `--image-pubkey` when supplied), stages verified checkpoint sections byte for byte into an isolated temporary directory cleaned up on exit, and refuses `--slide` because `.tfimage` checkpoints are read-only.

Host tests run without a GPU:

```sh
zig build test-tfimage-host
zig build test-image-cli-host
```

## Sections

| Kind | Number | Belongs to | Contents |
| --- | --- | --- | --- |
| manifest | 1 | every chip | the model, the engine version and the chips with kernels, as JSON |
| config | 2 | every chip | `config.json` and the files like it |
| tokenizer | 3 | every chip | the tokenizer files |
| golden | 4 | one chip | greedy replies recorded on that chip, kept as `token_sha256` values |
| schedule | 5 | one chip | tuned Myelin schedules, which the format treats as opaque bytes |
| kernel | 6 | one chip | a metallib, fatbin or cubin |
| weights | 7 | every chip | the checkpoint's shards |

The builder stores every payload byte for byte. It never converts, repacks or requantizes a weight.
It writes the manifest itself, from the engine version, the model and the kernels it was given.

## Chips

A tag names one chip: `apple-m5`, `cuda-sm121`, `cpu-arm64` or `cpu-x86_64`.
On disk it is the family (apple 1, cuda 2, cpu 3) in the high 16 bits of a `u32` and the variant in the low 16.
The variant is the M generation for apple, ten times the major SM version plus the minor for cuda, and 1 for arm64 or 2 for x86_64.

A host gets the kernels built for its own chip.
On CUDA 8.x it can also get an older minor's, by the same rule as the engine's embedded fatbins, and the newest that fits wins.
Any other host is refused, so an `apple-m4` never runs `apple-m5` kernels.

Schedules and golden suites match their own chip only.
Two GPU families can round differently and still both be right, so a reply recorded on one proves nothing about another.

## Bytes

Numbers are little-endian.

| Offset | Bytes | Field |
| --- | --- | --- |
| 0 | 8 | `TFIMAGE` and a zero byte |
| 8 | 4 | version, 1 |
| 12 | 4 | number of sections |
| 16 | 8 | file size |
| 24 | 8 | number of leaves |
| 32 | 32 | image ID |
| 64 | 128 | signature block |
| 192 | 192 per section | section table |
| after the table | 32 per leaf | leaf digests |
| after the digests | | payloads, in table order |

Each row of the table has these fields:

| Offset | Bytes | Field |
| --- | --- | --- |
| 0 | 4 | kind |
| 4 | 4 | chip tag, 0 for every chip |
| 8 | 8 | payload offset |
| 16 | 8 | payload size, never 0 |
| 24 | 8 | index of the payload's first leaf |
| 32 | 32 | Merkle root |
| 64 | 128 | name, padded with zeros |

Rows ascend by kind, then chip tag, then name.
Payloads follow in the same order, weights on 64 KiB boundaries and the rest on 64-byte ones, with zeros between them.
The reader refuses any other arrangement, so one set of sections has exactly one encoding.

A name is a path inside the model folder, made of letters, digits, `.`, `_` and `-` joined by `/`.

## Hashes and the image ID

Each payload is cut into 1 MiB leaves and hashed with SHA-256 as RFC 6962 describes.
A leaf is hashed behind a zero byte and a pair of nodes behind a one byte, so neither can pass for the other.

The image ID is SHA-256 over `tensorfold-image-v1\n`, the first 32 bytes of the file and the section table.
The table holds every payload's root, so the ID covers everything in the file but the signature.

## Signatures

The signature block is all zeros for an unsigned image. Otherwise it holds:

| Offset | Bytes | Field |
| --- | --- | --- |
| 0 | 4 | algorithm, 1 for Ed25519 |
| 4 | 28 | zeros |
| 32 | 32 | public key |
| 64 | 64 | signature over `tensorfold-image-signature-v1\n` and the image ID |

Signing an image does not change its ID.

The key inside an image proves nothing alone, because anyone who alters a file can sign it again with a key of their own.
So every caller has to say whom it trusts.
`.signers` opens only what a listed key signed. `.anyone` opens any intact image, and the caller then compares the ID with one it already has.

## What is checked, and when

Opening an image checks the header, the ID, the signature, every table row, the padding, each Merkle root and the manifest.
It does not read the other payloads. For a 100 GB image that comes to about 6 MB of hashing.

`Section.read` hashes a payload before returning it, and `readRange` hashes only the leaves a range touches.
`Image.verifyAll` hashes every payload. `Section.unverified` is the raw bytes, for code that checks them some other way.

`Mapped` maps the file read-only. As with any mapped file, it must not change while it is open.

## Limits of version 1

- Hashing runs on one thread.
- The CUDA AOT loader reads a folder, so an AOT set cannot load from an image until it can take bytes.
- Kernels only fit the engine that launches them. The manifest names that engine, and a loader has to compare it with its own.
- A reader refuses kinds and chip families it does not know. Adding one is a format change.
