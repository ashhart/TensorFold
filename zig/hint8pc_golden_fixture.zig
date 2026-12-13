//! Pinned HINT8-PC golden vectors produced by Refract's own `packHint8PcCpu` /
//! `dequantHint8PcCpu` (CerebralCoding/refract, Apache-2.0, `src/core/quant.zig`)
//! compiled with Zig 0.17.1. Deterministic weights come from the LCG
//! `h = h*1664525 + 1013904223; u = (h>>8)/2^24; w = (u-0.5)*4`.
//!
//! v1: 4x512  seed 0x52454652  wseed 0xdeadbeef
//! v2: 3x768  seed 0x52454652  wseed 0xcafe1234
//! v3: 5x256  seed 0x00000000  wseed 0x7e57c0de
pub const v1_weights = @embedFile("tests/fixtures/hint8pc/v1_weights.bin");
pub const v1_packed = @embedFile("tests/fixtures/hint8pc/v1_packed.bin");
pub const v1_dequant = @embedFile("tests/fixtures/hint8pc/v1_dequant.bin");
pub const v2_weights = @embedFile("tests/fixtures/hint8pc/v2_weights.bin");
pub const v2_packed = @embedFile("tests/fixtures/hint8pc/v2_packed.bin");
pub const v2_dequant = @embedFile("tests/fixtures/hint8pc/v2_dequant.bin");
pub const v3_weights = @embedFile("tests/fixtures/hint8pc/v3_weights.bin");
pub const v3_packed = @embedFile("tests/fixtures/hint8pc/v3_packed.bin");
pub const v3_dequant = @embedFile("tests/fixtures/hint8pc/v3_dequant.bin");
