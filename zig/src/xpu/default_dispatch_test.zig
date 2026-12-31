//! Default XPU dispatch against main: decode attention and the int4 GEMMs through the real launchers, recorded.
const std = @import("std");
const builtin = @import("builtin");
const ze = @import("ze");
const q = @import("qwen27.zig");
const fwd = @import("forward.zig");
const attn_round = @import("attn_round.zig");
const biascorr = @import("biascorr.zig");
const fake = @import("ze_fake_test.zig");
const prefix_ref = @import("core").contract.xpu_ref.prefix;

const env = @import("sys").env;

fn ptr(n: usize) *anyopaque {
    return @ptrFromInt(0x10_0000 + n * 0x1000);
}

fn device() q.Dev {
    return .{ .g = fake.gpu(), .list = null, .k = fake.kernels(@FieldType(q.Dev, "k")) };
}

fn acts() q.Acts {
    var a: q.Acts = undefined;
    inline for (.{ "q", "pm", "pl", "po", "pmp", "plp", "pop", "y", "tree", "chain", "mt", "mpos", "h", "p", "ahi", "alo", "pscr" }, 1..) |f, i| @field(a, f) = ptr(i);
    return a;
}

/// A round as forwardRunner builds it for `T` rows at p0, one stream or several, chain or tree.
fn round(a: *const q.Acts, T: u32, p0: u32, multi: bool, tree: bool) attn_round.Round {
    const ctx = if (multi) p0 + 15 + 1 else p0 + T;
    return .{
        .T = T,
        .p0 = p0,
        .ns = (ctx + q.SPLIT - 1) / q.SPLIT,
        .multi_max_pos = if (multi) p0 + 15 else null,
        .tree_mode = tree,
        .tree = if (tree) a.tree else null,
        .table = if (tree) a.tree else a.chain,
        .mt = if (multi) a.mt else null,
        .mpos = if (multi) a.mpos else null,
    };
}

/// Main's decode attention before XPU_ATTN_PREF: attn_decode (attn_decode1 for one bf16 stream at TP 1), attn_merge.
fn expectMain(d: *q.Dev, a: *const q.Acts, r: attn_round.Round) !void {
    const sh = q.tpShape();
    const kc = ptr(40);
    const vc = ptr(41);
    const tree = if (r.multi_max_pos != null) r.tree else @as(?*anyopaque, r.table);
    try std.testing.expectEqual(@as(usize, 2), fake.count);
    const one = r.multi_max_pos == null and fwd.kvCap() == 0 and q.TP == 1;
    try fake.expectLaunch(0, if (one) d.k.attn_decode1 else d.k.attn_decode, .{ .x = r.T, .y = sh.akv, .z = r.ns }, .{ a.q, kc, vc, a.pm, a.pl, a.po, @as(i32, @intCast(r.p0)), @as(i32, @intCast(r.ns)), @as(f32, 1.0 / 16.0), tree, r.mt, r.mpos, fwd.kvCap() });
    try fake.expectLaunch(1, d.k.attn_merge, .{ .x = sh.aq * 16, .y = r.T }, .{ a.pm, a.pl, a.po, a.y, @as(i32, @intCast(r.p0)), @as(i32, @intCast(r.ns)), r.table, r.mpos });
}

/// Runner.init's option read on a refused config.json: it stops before any device, with XPU_ATTN_PREF as `v`.
fn openOptions(v: ?[:0]const u8) !void {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "[]" });
    const dir = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer std.testing.allocator.free(dir);
    if (v) |s| _ = env.setenv("XPU_ATTN_PREF", s, 1) else _ = env.unsetenv("XPU_ATTN_PREF");
    defer _ = env.unsetenv("XPU_ATTN_PREF");
    try std.testing.expectError(error.BadQwenConfig, q.Runner.init(dir, 4096));
}

test "xpu default: XPU_ATTN_PREF unset or 0 launches main's attn_decode and attn_merge with main's arguments" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // the open reads with std.c (XPU runs on Linux)
    if (std.c.getenv("XPU_ATTN_PREF") != null) return error.SkipZigTest; // the test owns the variable
    const tp = q.TP;
    const kv_i8 = q.kv_i8;
    const ctx = q.MAX_CTX;
    defer {
        q.TP = tp;
        q.kv_i8 = kv_i8;
        q.MAX_CTX = ctx;
    }
    var d = device();
    defer fake.release(&d.g);
    const a = acts();
    for ([_]?[:0]const u8{ null, "0" }) |v| {
        try openOptions(v);
        try std.testing.expectEqual(@as(u32, 0), q.attn_pref);
        for ([_]u32{ 1, 2, 4 }) |t| for ([_]bool{ false, true }) |int8| for ([_]u32{ 0, 100, 1024, 1025, 1040, 5000, 32000 }) |p0| {
            for ([_]u32{ 1, 4, 16 }) |T| for ([_][2]bool{ .{ false, false }, .{ false, true }, .{ true, false }, .{ true, true } }) |m| {
                q.TP = t;
                q.kv_i8 = int8;
                const r = round(&a, T, p0, m[0], m[1]);
                fake.reset();
                try attn_round.decode(&d, &a, ptr(40), ptr(41), r);
                try expectMain(&d, &a, r);
            };
        };
    }
}

test "xpu default: XPU_ATTN_PREF=128 keeps its prefix chunks, tail and merge2 past 1040 keys, main's pair below" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    if (std.c.getenv("XPU_ATTN_PREF") != null) return error.SkipZigTest;
    const pref = q.attn_pref;
    const kv_i8 = q.kv_i8;
    const tp = q.TP;
    const ctx = q.MAX_CTX;
    defer {
        q.attn_pref = pref;
        q.kv_i8 = kv_i8;
        q.TP = tp;
        q.MAX_CTX = ctx;
    }
    try openOptions("128");
    try std.testing.expectEqual(@as(u32, 128), q.attn_pref);
    var d = device();
    defer fake.release(&d.g);
    const a = acts();
    const sh = q.tpShape();
    const kc = ptr(40);
    const vc = ptr(41);
    for ([_]bool{ false, true }) |int8| {
        q.kv_i8 = int8;
        // one stream, 4 chain rows at p0 5000: (5015 - 16) / 128 = 39 chunks, 33 tail slices
        const r = round(&a, 4, 5000, false, false);
        fake.reset();
        try attn_round.decode(&d, &a, kc, vc, r);
        try std.testing.expectEqual(@as(usize, 3), fake.count);
        const npc: i32 = @intCast(q.MAX_CTX / 128 + 1);
        const scale: f32 = 1.0 / 16.0;
        const pg: ze.GroupCount = .{ .x = 3, .y = sh.akv, .z = 39 };
        if (int8)
            try fake.expectLaunch(0, d.k.attn_pref8, pg, .{ a.q, kc, vc, a.pmp, a.plp, a.pop, @as(i32, 4), npc, @as(i32, 128), scale, r.mt, r.mpos, fwd.kvCap() })
        else
            try fake.expectLaunch(0, d.k.attn_pref, pg, .{ a.q, kc, vc, a.pmp, a.plp, a.pop, @as(i32, 4), npc, @as(i32, 128), scale, r.mt, r.mpos });
        try fake.expectLaunch(1, d.k.attn_tail, .{ .x = 4, .y = sh.akv, .z = 33 }, .{ a.q, kc, vc, a.pm, a.pl, a.po, @as(i32, 5000), @as(i32, 33), scale, @as(?*anyopaque, r.table), r.mt, r.mpos, fwd.kvCap(), @as(i32, 128) });
        try fake.expectLaunch(2, d.k.attn_merge2, .{ .x = sh.aq, .y = 4 }, .{ a.pmp, a.plp, a.pop, a.pm, a.pl, a.po, a.y, @as(i32, 5000), npc, @as(i32, 128), @as(i32, 33), r.table, r.mpos });
        // below PREMIN + 16 keys, and multi-stream tree rounds, stay on main's pair
        for ([_]attn_round.Round{ round(&a, 16, 1024, false, true), round(&a, 4, 5000, true, true) }) |old| {
            fake.reset();
            try attn_round.decode(&d, &a, kc, vc, old);
            try expectMain(&d, &a, old);
        }
    }
}

test "xpu default: the contract's prefix geometry is the launcher's own" {
    for ([_]u32{ 64, 96, 128, 1024, 4096 }) |pre| {
        try std.testing.expectEqual(@as(usize, attn_round.tailSlices(pre)), prefix_ref.tailSlices(pre));
        for (0..40000) |top| try std.testing.expectEqual(@as(usize, attn_round.chunks(pre, @intCast(top))), prefix_ref.chunksAt(top, pre));
    }
    try std.testing.expectEqual(@as(usize, attn_round.PREMIN), prefix_ref.premin);
}

/// Main's twelve GEMM arguments and, appended, the bias a projection without a sidecar leaves null.
fn expectGemm(i: usize, k: ze.H, groups: ze.GroupCount, w: q.Proj, out: *anyopaque, m: u32, narrow_scratch: ?*anyopaque) !void {
    const nil: ?*anyopaque = null;
    const M: i32 = @intCast(m);
    const N: i32 = @intCast(w.n);
    const K: i32 = @intCast(w.k);
    const G: i32 = @intCast(w.k / w.gs);
    const mp: i32 = @intCast((m + 7) / 8 * 8);
    const h = ptr(13);
    if (narrow_scratch) |s|
        try fake.expectLaunch(i, k, groups, .{ h, w.w, w.s, w.bg, out, M, N, K, ptr(15), ptr(16), mp, G, s, nil })
    else
        try fake.expectLaunch(i, k, groups, .{ h, w.w, w.s, w.bg, out, M, N, K, ptr(15), ptr(16), mp, G, nil });
}

test "xpu default: a projection without a BiasCorr sidecar keeps main's GEMM arguments and appends a null bias" {
    var d = device();
    defer fake.release(&d.g);
    const out = ptr(30);
    for ([_]u32{ 64, 128 }) |gs| {
        const g128 = gs == 128;
        const k = d.k;
        for ([_]struct { n: u32, wide: bool, m: u32 }{
            .{ .n = 248320, .wide = true, .m = 1 },
            .{ .n = 5120, .wide = true, .m = 4 },
            .{ .n = 5120, .wide = false, .m = 16 },
            .{ .n = 14336, .wide = true, .m = 64 },
            .{ .n = 5120, .wide = false, .m = 100 },
        }) |c| {
            const w: q.Proj = .{ .w = ptr(20), .s = ptr(21), .bg = ptr(22), .n = c.n, .k = 5120, .wide = c.wide, .gs = gs };
            try std.testing.expect(w.bias == null);
            fake.reset();
            try fwd.gemmRows(&d, ptr(17), ptr(13), ptr(15), ptr(16), w, out, c.m, c.m > 16);
            try std.testing.expectEqual(@as(usize, 1), fake.count);
            const z = ((c.m + 63) / 64 + 7) / 8;
            if (c.m <= 16 and c.wide and c.n >= 30000)
                try expectGemm(0, if (g128) k.dec_wide64_g128 else k.dec_wide64, .{ .x = 1, .y = c.n / 256 }, w, out, c.m, null)
            else if (c.m <= 16 and c.wide)
                try expectGemm(0, if (g128) k.dec_wide_g128 else k.dec_wide, .{ .x = 1, .y = c.n / 128 }, w, out, c.m, null)
            else if (c.m <= 16)
                try expectGemm(0, if (g128) k.dec_narrow_g128 else k.dec_narrow, .{ .x = 1, .y = c.n / 32 }, w, out, c.m, null)
            else if (c.wide)
                try expectGemm(0, if (g128) k.ngen_wide_g128 else k.ngen_wide, .{ .x = 8, .y = c.n / 256, .z = z }, w, out, c.m, null)
            else
                try expectGemm(0, if (g128) k.ngen_narrow_g128 else k.ngen_narrow, .{ .x = 8, .y = c.n / 256, .z = z }, w, out, c.m, ptr(17));
            // Runner.init checks these kernels at 13 arguments (w4g_s4dpb: 14), the null bias the last
            try std.testing.expectEqual(@as(usize, if (c.m > 16 and !c.wide) 14 else 13), fake.launches[0].n);
        }
        // the fused gate|up SwiGLU prompt GEMM, then its row sums
        var a = acts();
        const w: q.Proj = .{ .w = ptr(20), .s = ptr(21), .bg = ptr(22), .n = 34816, .k = 5120, .wide = true, .gs = gs, .ilv = true };
        fake.reset();
        _ = try fwd.mlpIn(&d, &a, w, 64, 7, false, true);
        try std.testing.expectEqual(@as(usize, 2), fake.count);
        const nil: ?*anyopaque = null;
        const swiglu = if (g128) k.ngen_swiglu_g128 else k.ngen_swiglu;
        try fake.expectLaunch(0, swiglu, .{ .x = 8, .y = 34816 / 256, .z = 1 }, .{ a.h, w.w, w.s, w.bg, a.p, @as(i32, 64), @as(i32, 34816), @as(i32, 5120), a.ahi, a.alo, @as(i32, 64), @as(i32, @intCast(5120 / gs)), nil });
        try fake.expectLaunch(1, k.rowsums_ff, .{ .x = 64 }, .{ a.p, a.ahi, a.alo, @as(i32, 7), q.rot_on });
    }
}

test "xpu default: an unset or empty XPU_BIASCORR_FILE opens no sidecar and tracks no projection" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    if (std.c.getenv("XPU_BIASCORR_FILE") != null) return error.SkipZigTest; // the test owns the variable
    defer _ = env.unsetenv("XPU_BIASCORR_FILE");
    var ckpt: q.Checkpoint = .{};
    defer ckpt.deinit();
    for ([_]?[:0]const u8{ null, "" }) |v| {
        if (v) |s| _ = env.setenv("XPU_BIASCORR_FILE", s, 1) else _ = env.unsetenv("XPU_BIASCORR_FILE");
        try std.testing.expect(!biascorr.envEnabled());
        var s = try biascorr.BiasSidecar.openFromEnv(std.testing.allocator, &ckpt);
        defer s.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 0), s.count);
        try std.testing.expect(s.tracker() == null);
        try std.testing.expectEqual(@as(usize, 0), ckpt.tensors.items.len);
    }
}
