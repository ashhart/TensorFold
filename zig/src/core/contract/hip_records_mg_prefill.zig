//! Gate 5's records of Muse Glimmer's lossless NVFP4 prompt products (muse_glimmer/nvfp4_prefill.hip), gfx12 only.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;
const off: U = .{ .vgprs = 0, .served = false };

/// A launch and its gfx1201 (VGPRs, SGPRs, static LDS bytes, bound); the other chips keep empty bodies.
fn launch(comptime symbol: []const u8, threads: u32, u: [4]u32) Record {
    const l: limits.HipLaunch = .{ .name = "mg_prefill " ++ symbol, .symbol = symbol, .image = "mg_prefill", .threads = threads };
    return .{ .launch = l, .usage = .{ off, off, off, .{ .vgprs = u[0], .sgprs = u[1], .lds = u[2], .bound = u[3] } } };
}

pub const records = [_]Record{
    // 256 x 128 outputs a 256-thread block, <=192 VGPRs, conflict-free 32 KiB LDS, 2 WG/CU
    launch("tf_mg_pre_gemm_bf16", 256, .{ 188, 40, 32768, 256 }),
    launch("tf_mg_pre_swiglu_bf16", 256, .{ 192, 44, 32768, 256 }),
    // 512 rows on 16 waves, a block a WGP
    launch("tf_mg_pre_gemm_bf16_tall", 512, .{ 187, 37, 32768, 512 }),
    launch("tf_mg_pre_swiglu_bf16_tall", 512, .{ 192, 44, 32768, 512 }),
};
