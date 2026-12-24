# FITQ 2.0 Conformance Fixtures

Deterministic, synthetic, canonical FITQ 2.0 checkpoint fixtures pinned for host reader, folder discovery, and decoder conformance testing (`zig/src/core/fitq2_test.zig`).

All weights, scales, and sign masks in these fixtures are deterministically generated synthetic data (xorshift32 seeded at `0x12345678`, normal positive FP32 row scales, zero-padded LSB-first sign words).

## `mixed16/`

A minimal single-shard FITQ 2.0 checkpoint folder exercising:

- Canonical ASCII `fitq_manifest.json` (`format = "FITQ"`, `version = 2`, `tile_order = "input_major"`, `meta.snapshot = "2.0-dev"`, `meta.partial = null`)
- Signed `meta.signature` and normative float-free layout-invariant `meta.weights_sha256`
- Sibling integrity via `meta.source_files` (`config.json` and `tokenizer.json`) and `meta.model` (`model_type = "fitq2_golden"`, `config_sha256`)
- One 256-byte part-aligned, 16 KiB-aligned safetensors shard (`model.safetensors`, `data_offset = 2304`, total `16384` bytes)
- Nine records spanning mixed FITQ 2.0 packed codes, `plain8`, shared `signs`, and `exact`:
  - `m.fq0p5` (`packed`, `fq0p5`, `[16, 16]`, `rot_in = 16`, `rot_out = 1`, `sign_in = "s.in16"`)
  - `m.fq2` (`packed`, `fq2`, `[16, 16]`, `rot_in = 16`, `rot_out = 16`, `sign_in = "s.in16"`, `out_signs`)
  - `m.fq3p5` (`packed`, `fq3p5`, `[16, 16]`, `rot_in = 16`, `rot_out = 1`, `sign_in = "s.in16"`)
  - `m.fq4` (`packed`, `fq4`, `[32, 32]`, 2x2 input-major tiles `[2, 2, 32]`, `rot_in = 32`, `rot_out = 32`, `sign_in = "s.in32"`, `out_signs`)
  - `m.fq6` (`packed`, `fq6`, `[16, 16]`, `rot_in = 1`, `rot_out = 1`, `sign_in = null`)
  - `m.plain8` (`plain8`, `[16, 16]`, `rot_in = 16`, `rot_out = 16`, `sign_in = "s.in16"`, `out_signs`)
  - `s.in16` (`signs`, `n = 16`, `block = 16`, zero-padded unused upper 16 bits)
  - `s.in32` (`signs`, `n = 32`, `block = 32`)
  - `x.exact` (`exact`, `BF16`, `[2, 4]`)

### Pinned Checksums

- `meta.weights_sha256`: `b279894994c437365027ac676d5f9665b0e1bf2481783a9d1b0d763b98804f63`
- `meta.signature`: `30ea5878370ba0b183c51005eb53058b61618a0ba2818e7d148a48ca416032f9`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `mixed16/config.json` | 155 | `e673f8efb90cacacdedecfe4f7fc8c47fc845e0b3c8089846740d9190ce898f1` |
| `mixed16/tokenizer.json` | 18 | `e4c5e2a41b2a136d0ee312fbb56f3a1c38608f21b72503435b8877d034ba8f9d` |
| `mixed16/fitq_manifest.json` | 3724 | `86503a3e4fda4c3adb62a0f174c16ccef7c93dcc95b558953216f17efd0b02a9` |
| `mixed16/model.safetensors` | 16384 | `25c371518914b0633459f0ba36dddac190d3c9254465af634ae4dd6001c1f98b` |

### Pinned Decoded Rotated-Basis FP32 Hashes

Cross-checked independently between the Zig decoder (`zig/src/core/fitq2_codes.zig`) and the Python reference decoder (`tools/fitq2_quant/bridge.py`):

| Tensor | Code / Kind | Shape | Rotated FP32 SHA-256 |
| --- | --- | --- | --- |
| `m.fq0p5` | `fq0p5` | `[16, 16]` | `83e7bc46f6e9b0ffc2c793d83a69b3085a668d350bf114c8feedb5762eca52c7` |
| `m.fq2` | `fq2` | `[16, 16]` | `ea73102c6153e342bb2fa3ac34273923e9ce28e3e96eeb8f70b434e4c9c93e9b` |
| `m.fq3p5` | `fq3p5` | `[16, 16]` | `7d1d085c787c3d4d89eed28e3c313a4168bdb8d3fe1c520f07a4bfc11f64a5c5` |
| `m.fq4` | `fq4` | `[32, 32]` | `abdbc08257b4a2de7d5e6329bf8f013ac42725c7cfef9ea3a1e4f4ad309a6bd7` |
| `m.fq6` | `fq6` | `[16, 16]` | `dbea61ff51fab518a52c7f63ae4052b5be85138a3833ac44ed359734512beab1` |
| `m.plain8` | `plain8` | `[16, 16]` | `e9187e97737dc89d03ab341994e730939a6c3a9cdfe92227d14a29db7438315b` |
