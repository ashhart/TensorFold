//! TF_METAL_FP8_NAX41 at each family's real load site under a counting fake Metal: default 0 never loads `*_nax41`.
const std = @import("std");
const fake = @import("metal");
const ling = @import("families/ling/native_kernels_init_test.zig");
const dory = @import("families/dory/metal_pipes.zig");
const ink = @import("families/inkling2/metal_exl3/fp8_matmul.zig");
const ink_prefill = @import("families/inkling2/metal_exl3/fp8_prefill.zig");

const Raw = ?[:0]const u8;
const settings = [_]Raw{ null, "0", "1" };

fn on(raw: Raw) bool {
    return raw != null and std.mem.eql(u8, raw.?, "1");
}

fn expectClean() !void {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), fake.live_libs);
    try t.expectEqual(@as(usize, 0), fake.live_pipes);
    try t.expectEqual(@as(usize, 0), fake.live_buffers);
    try t.expectEqual(@as(usize, 0), fake.double_frees);
}

test "TF_METAL_FP8_NAX41: Dory's FP8 head loads its nax41 GEMM and head pipelines only when it is exactly 1" {
    const t = std.testing;
    defer ling.setNax41(null) catch {};
    for (settings) |raw| for ([_]bool{ false, true }) |units| {
        try ling.setNax41(raw);
        fake.reset(units);
        var p = try dory.Fp8HeadPipes.load(.{});
        switch (p) {
            .nax => |n| {
                try t.expect(units);
                try t.expectEqual(on(raw), n.gemm_nax41 != null);
                try t.expectEqual(on(raw), n.head_nax41 != null);
            },
            .m3 => try t.expect(!units),
        }
        p.deinit();
        try expectClean();
    };
    for (ling.nax41_refused) |bad| {
        try ling.setNax41(bad);
        fake.reset(true);
        try t.expectError(error.InvalidEnvironment, dory.Fp8HeadPipes.load(.{}));
        try t.expectEqual(@as(usize, 0), fake.lib_calls);
        try expectClean();
    }
}

test "TF_METAL_FP8_NAX41: Inkling 2 EXL3 FP8 decode, logits and prefill load nax41 only when it is exactly 1" {
    const t = std.testing;
    defer ling.setNax41(null) catch {};
    for (settings) |raw| for ([_]bool{ false, true }) |units| for ([_]bool{ false, true }) |prefill| {
        try ling.setNax41(raw);
        fake.reset(units);
        fake.buffers_ok = true;
        var p = try ink.Pipelines.loadWith(.{}, prefill);
        const want41 = units and on(raw);
        try t.expectEqual(units, p.use_nax);
        try t.expectEqual(want41, p.nax41 != null);
        try t.expectEqual(units and prefill, p.prefill != null);
        if (p.prefill) |pf| {
            try t.expectEqual(want41, pf.gemm_nax41 != null);
            try t.expectEqual(want41, pf.proj6_nax41 != null);
            // Off, the scratch the v1.5.1 dequantize-then-GEMM prefill needs is allocated as before.
            try t.expectEqual(!want41, pf.w_bf16 != null);
        }
        p.deinit();
        try expectClean();
    };
    for (ling.nax41_refused) |bad| {
        try ling.setNax41(bad);
        fake.reset(true);
        fake.buffers_ok = true;
        try t.expectError(error.InvalidEnvironment, ink.Pipelines.loadWith(.{}, true));
        try t.expectEqual(@as(usize, 0), fake.lib_calls);
        try expectClean();
    }
}

test "Inkling 2 EXL3 FP8 prefill: a false nax41 argument loads no nax41 pipeline even when the library has them" {
    const t = std.testing;
    for ([_]bool{ false, true }) |nax41| {
        fake.reset(true);
        fake.buffers_ok = true;
        const lib = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
        var pf = try ink_prefill.Pipelines.load(.{}, lib, nax41);
        try t.expectEqual(nax41, pf.gemm_nax41 != null and pf.proj6_nax41 != null);
        try t.expectEqual(!nax41, pf.w_bf16 != null);
        pf.deinit();
        lib.deinit();
        try expectClean();
    }
}

test {
    _ = ling;
}
