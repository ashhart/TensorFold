//! The one arithmetic for quantized weights, `contract.quant`: every backend's suite compares its kernels with it.
const exact = @import("exact.zig");
const codes = @import("codes.zig");

pub const Exact = exact.Exact;
pub const Format = exact.Format;
pub const fp64 = exact.fp64;
pub const fp32 = exact.fp32;
pub const bf16 = exact.bf16;
pub const fp16 = exact.fp16;

pub const e4m3 = codes.e4m3;
pub const e2m1 = codes.e2m1;
pub const e2m1Nz5 = codes.e2m1Nz5;
pub const ue8m0 = codes.ue8m0;
pub const mxfp8 = codes.mxfp8;
pub const mxfp4 = codes.mxfp4;
pub const nvfp4 = codes.nvfp4;
pub const nvfp4Bf16 = codes.nvfp4Bf16;
pub const blockFp8 = codes.blockFp8;

pub const singles = @import("tables.zig").singles;
pub const doubles = @import("tables.zig").doubles;

pub const rescale = @import("rescale.zig");
pub const exl3 = @import("exl3.zig");
pub const tfq3 = @import("tfq3.zig");

test {
    _ = @import("quant_contract_test.zig");
}
