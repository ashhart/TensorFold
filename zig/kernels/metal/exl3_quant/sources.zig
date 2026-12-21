//! Metal kernel sources for the native EXL3 quantizer (FWHT, Viterbi 16-bit & 12-bit SRAM DDFSE, LDLQ).

/// Batched 128-point normalized Sylvester Hadamard along rows and columns.
pub const fwht = @embedFile("fwht.metal");
/// Codebook LUT builder and exact 2-pass tail-biting 65,536-state Viterbi + circular bit-packer.
pub const viterbi = @embedFile("viterbi.metal");
/// Fast 12-bit (4,096-state) Threadgroup-SRAM DDFSE tail-biting Viterbi + circular bit-packer (k < 4 + shared).
pub const viterbi_fast = @embedFile("viterbi_fast.metal");
/// Shared helpers and DP steps for exact 65,536-state Threadgroup-SRAM tail-biting Viterbi.
pub const viterbi_sram = @embedFile("viterbi_sram.metal");
/// Exact 65,536-state Threadgroup-SRAM tail-biting Viterbi kernels for integer widths 2..8 bpw.
pub const viterbi_sram_int = @embedFile("viterbi_sram_int.metal");
/// Exact 65,536-state Threadgroup-SRAM tail-biting Viterbi kernels for 3.5 bpw (h7).
pub const viterbi_sram_h7 = @embedFile("viterbi_sram_h7.metal");
/// Exact 65,536-state Threadgroup-SRAM tail-biting Viterbi kernels for 2.5 bpw (h5).
pub const viterbi_sram_h5 = @embedFile("viterbi_sram_h5.metal");
/// Specialized 12-bit SRAM DDFSE Viterbi kernels for k >= 4 (3 TGs/core, k4/k5 mul1 fast paths).
pub const viterbi_fast_ge4 = @embedFile("viterbi_fast_ge4.metal");
/// 1-barrier 32-bit Bitonic Island Beam-Viterbi (M=1024, full 16-bit states, 2.0-5.0 bpw, all codebooks).
pub const viterbi_beam = @embedFile("viterbi_beam.metal");
/// Rank-16/128 LDLQ error propagation and Metal 3 SGEMM kernels.
pub const ldlq_update = @embedFile("ldlq_update.metal");
/// Symmetric Gram W*W^T and Metal 4 NAX tensor-op GEMM/LDLQ kernels.
pub const ldlq_nax = @embedFile("ldlq_nax.metal");
/// GPU refit statistics, row/col scaling, strip permutation, clip-guard, and g-search MSE kernels.
pub const ldlq_refit = @embedFile("ldlq_refit.metal");
/// Combined EXL3 quantizer shader library containing all modules.
pub const all = fwht ++ "\n" ++ viterbi ++ "\n" ++ viterbi_fast ++ "\n" ++ viterbi_sram ++ "\n" ++
    viterbi_sram_int ++ "\n" ++ viterbi_sram_h7 ++ "\n" ++ viterbi_sram_h5 ++ "\n" ++
    viterbi_fast_ge4 ++ "\n" ++ viterbi_beam ++ "\n" ++ ldlq_update ++ "\n" ++
    ldlq_nax ++ "\n" ++ ldlq_refit;
