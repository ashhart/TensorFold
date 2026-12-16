//! Nanbeige4.3-3B's Gen12LP launches (nanbeige43.cl, lfm3.cl at GQ 6) and what the driver builds of their SPIR-V.
const std = @import("std");
const limits = @import("xpu_limits.zig");

const X = limits.XpuLaunch;
const U = limits.XpuUsage;

/// A launch as the binding sets it, what the driver reports for it, and its kernel's argument count.
pub const Record = struct { launch: X, usage: U, args: u32 };

const spv = limits.Format.spirv;

fn rec(name: []const u8, symbol: []const u8, image: []const u8, threads: [3]u32, slm: u32, args: u32) Record {
    return built(name, symbol, image, threads, slm, args, 16, 0);
}

/// A kernel the driver builds at its own SIMD width (no required sub-group), with the spill it reports.
fn built(name: []const u8, symbol: []const u8, image: []const u8, threads: [3]u32, slm: u32, args: u32, sub_group: u32, spill: u32) Record {
    return .{
        .launch = .{ .name = name, .symbol = symbol, .image = image, .format = spv, .threads = threads, .slm = slm, .sub_group = sub_group, .grf = 128 },
        .usage = .{ .threads = threads, .slm = slm, .sub_group = sub_group, .grf = 128, .spill = spill },
        .args = args,
    };
}

/// Every launch the Nanbeige forward makes of these images (glue's add_bf16 and attn's argmax are Nemotron's).
pub const records = [_]Record{
    // four outputs a lane: the driver spills 1024 bytes each (Iris Xe); without the four, decode ran 1.6x slower
    built("nanbeige43 nb_mv_w4", "nb_mv_w4", "nanbeige43", .{ 64, 1, 1 }, 0, 10, 16, 1024),
    built("nanbeige43 nb_mv_w8", "nb_mv_w8", "nanbeige43", .{ 64, 1, 1 }, 0, 10, 16, 1024),
    built("nanbeige43 nb_mv_head", "nb_mv_head", "nanbeige43", .{ 64, 1, 1 }, 0, 10, 16, 1024),
    // a 64 x 64 tile in 16 x 16 items, 8 KiB of local memory; int4 spills 1024 B at SIMD8 (Iris Xe), prefill only
    built("nanbeige43 nb_gemm_w4", "nb_gemm_w4", "nanbeige43", .{ 16, 16, 1 }, 8192, 10, 8, 1024),
    built("nanbeige43 nb_gemm_w8", "nb_gemm_w8", "nanbeige43", .{ 16, 16, 1 }, 8192, 10, 8, 0),
    built("nanbeige43 nb_gemm_head", "nb_gemm_head", "nanbeige43", .{ 16, 16, 1 }, 8192, 10, 8, 0),
    built("nanbeige43 nb_rope_store", "nb_rope_store", "nanbeige43", .{ 64, 1, 1 }, 0, 9, 16, 0),
    rec("nanbeige43 lfm3_gq6 lfm3_rmsnorm", "lfm3_rmsnorm", "lfm3_gq6", .{ 256, 1, 1 }, 64, 5),
    // six query heads a KV head: six sub-groups of 16 a work-group
    rec("nanbeige43 lfm3_gq6 lfm3_attn_partial", "lfm3_attn_partial", "lfm3_gq6", .{ 96, 1, 1 }, 0, 13),
    rec("nanbeige43 lfm3_gq6 lfm3_attn_merge_gate", "lfm3_attn_merge_gate", "lfm3_gq6", .{ 16, 1, 1 }, 0, 10),
    built("nanbeige43 lfm3_gq6 lfm3_swiglu", "lfm3_swiglu", "lfm3_gq6", .{ 64, 1, 1 }, 0, 4, 16, 0),
};

/// Gate 5's planted control: the attention partials at 768 work-items, past what a Gen12LP work-group holds.
pub const control: Record = blk: {
    var r = rec("control: nanbeige43 lfm3_attn_partial at 768 work-items", "lfm3_attn_partial", "lfm3_gq6", .{ 768, 1, 1 }, 0, 13);
    r.usage.threads = .{ 96, 1, 1 };
    break :blk r;
};

/// Every problem the records have against the Gen12LP row from their declarations alone; returns how many.
pub fn check(a: std.mem.Allocator, out: *std.ArrayList(u8)) !usize {
    var n: usize = 0;
    for (records) |r| n += try limits.fits(r.launch, limits.gen12lp, out, a);
    return n;
}

test "every Nanbeige4.3-3B XPU launch fits Gen12LP, and the planted control does not" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), try check(a, &out));
    try std.testing.expect(try limits.fits(control.launch, limits.gen12lp, &out, a) > 0);
    var legal = control.launch;
    legal.threads = .{ 96, 1, 1 };
    try std.testing.expectEqual(@as(usize, 0), try limits.fits(legal, limits.gen12lp, &out, a));
}
