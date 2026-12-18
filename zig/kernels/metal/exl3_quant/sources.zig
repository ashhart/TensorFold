//! Metal kernel sources for the native EXL3 quantizer (FWHT, Viterbi 16-bit & 12-bit SRAM DDFSE, LDLQ).

/// Batched 128-point normalized Sylvester Hadamard along rows and columns.
pub const fwht = @embedFile("fwht.metal");
/// Codebook LUT builder and exact 2-pass tail-biting 65,536-state Viterbi + circular bit-packer.
pub const viterbi = @embedFile("viterbi.metal");
/// Fast 12-bit (4,096-state) Threadgroup-SRAM DDFSE tail-biting Viterbi + circular bit-packer (k < 4 + shared).
pub const viterbi_fast = @embedFile("viterbi_fast.metal");
/// Lossless Threadgroup-SRAM exact 65,536-state tail-biting Viterbi for integer widths 2..8 bpw and 2.5/3.5 bpw.
pub const viterbi_sram = @embedFile("viterbi_sram.metal") ++ "\n" ++
    @embedFile("viterbi_sram_int.metal") ++ "\n" ++
    @embedFile("viterbi_sram_h7.metal") ++ "\n" ++
    @embedFile("viterbi_sram_h5.metal") ++ "\n" ++
    @embedFile("viterbi_sram_k2.metal");
/// Specialized 12-bit SRAM DDFSE Viterbi kernels for k >= 4 (3 TGs/core, k4/k5 mul1 fast paths).
pub const viterbi_fast_ge4 = @embedFile("viterbi_fast_ge4.metal");
/// 1-barrier 32-bit Bitonic Island Beam-Viterbi (M=1024, full 16-bit states, 2.0-5.0 bpw, all codebooks).
pub const viterbi_beam = @embedFile("viterbi_beam.metal");
/// Rank-16/128 LDLQ error propagation, Metal 3/4 NAX GEMMs, Gram W*W^T, and GPU refit/utility kernels.
pub const ldlq_update = @embedFile("ldlq_update.metal") ++ "\n" ++
    @embedFile("ldlq_gemm.metal") ++ "\n" ++
    @embedFile("ldlq_refit.metal");
/// Combined EXL3 quantizer shader library containing all seven modules.
pub const all = fwht ++ "\n" ++ viterbi ++ "\n" ++ viterbi_fast ++ "\n" ++ viterbi_sram ++ "\n" ++ viterbi_fast_ge4 ++ "\n" ++ viterbi_beam ++ "\n" ++ ldlq_update;
