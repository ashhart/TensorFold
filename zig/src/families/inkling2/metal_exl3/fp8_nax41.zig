//! Optional Metal 4.1 native half x metal_fp8_e4m3_format NAX pipelines for Inkling 2 Mini.
const std = @import("std");
const mtl = @import("metal");

pub const gemm_names = [_][:0]const u8{
    "tf_ink2_fp8_gemm_nax41_r8",
    "tf_ink2_fp8_gemm_nax41_r16",
    "tf_ink2_fp8_gemm_nax41_r32",
    "tf_ink2_fp8_gemm_nax41_r64",
    "tf_ink2_fp8_gemm_nax41_pf64",
};

pub const proj6_names = [_][:0]const u8{
    "tf_ink2_fp8_proj6_nax41_r8",
    "tf_ink2_fp8_proj6_nax41_r16",
    "tf_ink2_fp8_proj6_nax41_r32",
    "tf_ink2_fp8_proj6_nax41_r64",
    "tf_ink2_fp8_proj6_nax41_pf64",
};

pub const logits_names = [_][:0]const u8{
    "tf_ink2_fp8_logits_nax41_r8",
    "tf_ink2_fp8_logits_nax41_r16",
    "tf_ink2_fp8_logits_nax41_r32",
    "tf_ink2_fp8_logits_nax41_r64",
};

pub const gemm_threads = [_]usize{ 32, 32, 32, 64, 128 };
pub const proj6_threads = [_]usize{ 32, 32, 32, 128, 128 };
pub const logits_threads = [_]usize{ 32, 32, 64, 128 };

pub fn loadOne(device: mtl.Device, lib: mtl.Library, name: [:0]const u8, need_threads: usize) ?mtl.Pipeline {
    const p = mtl.Pipeline.initOptional(device, lib, name, false) catch return null;
    if (p.maxThreads() < need_threads) {
        p.deinit();
        return null;
    }
    return p;
}

fn loadArray(comptime N: usize, device: mtl.Device, lib: mtl.Library, names: [N][:0]const u8, thr: [N]usize) ?[N]mtl.Pipeline {
    var out: [N]mtl.Pipeline = undefined;
    var made: usize = 0;
    for (names, thr, &out) |nm, need, *dst| {
        const p = loadOne(device, lib, nm, need) orelse {
            for (out[0..made]) |prev| prev.deinit();
            return null;
        };
        dst.* = p;
        made += 1;
    }
    return out;
}

pub const Pipelines = struct {
    gemm: [5]mtl.Pipeline,
    proj6: [5]mtl.Pipeline,
    logits: [4]mtl.Pipeline,

    pub fn loadOptional(device: mtl.Device, lib: mtl.Library) ?Pipelines {
        const gemm = loadArray(5, device, lib, gemm_names, gemm_threads) orelse return null;
        const proj6 = loadArray(5, device, lib, proj6_names, proj6_threads) orelse {
            for (gemm) |p| p.deinit();
            return null;
        };
        const logits = loadArray(4, device, lib, logits_names, logits_threads) orelse {
            for (proj6) |p| p.deinit();
            for (gemm) |p| p.deinit();
            return null;
        };
        return .{ .gemm = gemm, .proj6 = proj6, .logits = logits };
    }

    pub fn deinit(p: *const Pipelines) void {
        for (p.logits) |pipe| pipe.deinit();
        for (p.proj6) |pipe| pipe.deinit();
        for (p.gemm) |pipe| pipe.deinit();
    }
};

test "inkling2 fp8_nax41 pipeline metadata matches kernel launch contracts" {
    try std.testing.expectEqual(@as(usize, 5), gemm_names.len);
    try std.testing.expectEqual(@as(usize, 5), proj6_names.len);
    try std.testing.expectEqual(@as(usize, 4), logits_names.len);
    try std.testing.expectEqual(@as(usize, 64), gemm_threads[3]);
    try std.testing.expectEqual(@as(usize, 128), proj6_threads[3]);
    try std.testing.expectEqual(@as(usize, 128), logits_threads[3]);
}
