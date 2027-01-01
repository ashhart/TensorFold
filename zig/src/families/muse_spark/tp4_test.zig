//! Host unit tests for Muse Spark TP=2 and TP=4 on 2x/4x DGX Sparks (GB10, sm_121, Refs #5935).
const std = @import("std");
const tp = @import("tp");
const cuda = @import("cuda");
const config = @import("config.zig");
const fwd = @import("forward.zig");
const exl3 = @import("exl3.zig");
const prompt_ = @import("prompt.zig");
const native = @import("native.zig");
const dc = @import("dflash2_config.zig");

/// Reference host model of glue.cu's `muse_parts_fold`: exact IEEE fp32 left-to-right rank0 + rank1 + ...
fn foldRankOrder(partials: []const f32, world: usize, elems: usize, out: []f32) void {
    for (0..elems) |i| {
        var acc: f32 = partials[i];
        for (1..world) |rk| acc = acc + partials[rk * elems + i];
        out[i] = acc;
    }
}

/// Reference host model of glue.cu's `muse_argmax_n`: 256-lane sweep + 128..1 tree reduction across world shards.
fn argmaxShardsModel(recv: []const f32, hl: fwd.Model.HeadLayout, row: usize, vocab: usize) i32 {
    const inf = std.math.inf(f32);
    var bv: [256]f32 = undefined;
    var bi: [256]i32 = undefined;
    for (0..256) |tid| {
        var best: f32 = -inf;
        var idx: i32 = 0x7fffffff;
        var col_base: usize = 0;
        for (0..hl.world) |rank| {
            if (col_base >= vocab) break;
            const sl = hl.slice(rank);
            const lim = @min(vocab - col_base, sl.width);
            const base = sl.offset + row * sl.width;
            var lc: usize = tid;
            while (lc < lim) : (lc += 256) {
                const c: i32 = @intCast(col_base + lc);
                const v = recv[base + lc];
                const nan_v = std.math.isNan(v);
                const nan_b = std.math.isNan(best);
                if (idx == 0x7fffffff or (nan_v and !nan_b) or (!nan_b and v > best)) {
                    best = v;
                    idx = c;
                }
            }
            col_base += sl.width;
        }
        bv[tid] = best;
        bi[tid] = idx;
    }
    var o: usize = 128;
    while (o > 0) : (o >>= 1) {
        for (0..o) |tid| {
            const v = bv[tid + o];
            const b = bv[tid];
            const i = bi[tid + o];
            const nv = std.math.isNan(v);
            const nb = std.math.isNan(b);
            const take = i != 0x7fffffff and
                (bi[tid] == 0x7fffffff or (nv and !nb) or
                    (nv == nb and (if (nv) i < bi[tid] else (v > b or (v == b and i < bi[tid])))));
            if (take) {
                bv[tid] = v;
                bi[tid] = i;
            }
        }
    }
    return bi[0];
}

/// Flat-vocabulary oracle matching contract_muse_route.zig's argmax rule: first NaN, else first maximum.
fn argmaxFlatRef(row: []const f32) i32 {
    var best: usize = 0;
    for (row, 0..) |v, i| {
        const b = row[best];
        if (std.math.isNan(b)) break;
        if (std.math.isNan(v) or v > b) best = i;
    }
    return @intCast(best);
}

test "Muse Spark TP=2 and TP=4 admission, refusal, and explain strings" {
    try config.admit(121, 2);
    try config.admit(121, 4);
    inline for (.{ 0, 1, 3, 5, 6, 8 }) |w| {
        try std.testing.expectError(error.MuseSparkUnsupportedWorld, config.admit(121, w));
    }
    inline for (.{ 80, 86, 89, 90, 120 }) |sm| {
        try std.testing.expectError(error.MuseSparkRequiresSm121, config.admit(sm, 2));
        try std.testing.expectError(error.MuseSparkRequiresSm121, config.admit(sm, 4));
    }
    const why = native.explain(null, error.MuseSparkUnsupportedWorld).?;
    try std.testing.expect(std.mem.indexOf(u8, why, "2 or 4") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "TF_TP_ROCE_RELAY=1") != null);
}

test "Muse Spark HeadLayout matches config.headCut and headStride for world 1, 2, and 4" {
    const cases = [_]struct { rows: usize, world: usize, n: usize }{
        .{ .rows = 202112, .world = 1, .n = 3 },
        .{ .rows = 202112, .world = 2, .n = 5 },
        .{ .rows = 202112, .world = 4, .n = 8 },
        .{ .rows = 204800, .world = 4, .n = 4 },
        .{ .rows = 640, .world = 4, .n = 2 },
        .{ .rows = 768, .world = 4, .n = 1 },
        .{ .rows = 896, .world = 4, .n = 7 },
    };
    for (cases) |tc| {
        const hl = fwd.Model.headLayout(tc.rows, tc.world, tc.n);
        try std.testing.expectEqual(tc.world, hl.world);
        const stride = config.headStride(tc.rows, tc.world);
        try std.testing.expectEqual(if (tc.world == 1) @as(usize, 0) else tc.n * stride, hl.part);
        var covered: usize = 0;
        for (0..tc.world) |rk| {
            const cut = config.headCut(tc.rows, rk, tc.world);
            const sl = hl.slice(rk);
            try std.testing.expectEqual(cut.lo, sl.lo);
            try std.testing.expectEqual(cut.hi - cut.lo, sl.width);
            try std.testing.expectEqual(covered, sl.lo);
            try std.testing.expectEqual(rk * hl.part, sl.offset);
            covered += sl.width;
        }
        try std.testing.expectEqual(tc.rows, covered);
    }
}

test "muse_parts_fold rank-order witness: strict rank0+rank1+rank2+rank3 is 0-ULP distinct from tree/reverse" {
    // 2^24 + 1 rounds to 2^24 (tie-to-even): sequential, pairwise tree, and reversed produce 3 distinct floats.
    const big: f32 = 16777216.0;
    const partials = [_]f32{ big, 1.0, 1.0, 1.0 };
    var folded: [1]f32 = undefined;
    foldRankOrder(&partials, 4, 1, &folded);
    const tree: f32 = (partials[0] + partials[1]) + (partials[2] + partials[3]);
    const reversed: f32 = ((partials[3] + partials[2]) + partials[1]) + partials[0];
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 16777216.0))), @as(u32, @bitCast(folded[0])));
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 16777218.0))), @as(u32, @bitCast(tree)));
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 16777220.0))), @as(u32, @bitCast(reversed)));
    // world=2 fold is bit-identical to direct y0 + y1 across finite, inf, and NaN terms.
    const two_parts = [_]f32{ 1.5, -0.25, std.math.inf(f32), std.math.nan(f32), -0.5, 0.25, -std.math.inf(f32), 2.0 };
    var out2: [4]f32 = undefined;
    foldRankOrder(&two_parts, 2, 4, &out2);
    for (0..4) |i| {
        const direct = two_parts[i] + two_parts[4 + i];
        if (std.math.isNan(direct)) {
            try std.testing.expect(std.math.isNan(out2[i]));
        } else {
            try std.testing.expectEqual(@as(u32, @bitCast(direct)), @as(u32, @bitCast(out2[i])));
        }
    }
}

test "muse_argmax_n multi-shard parity: world=2 and world=4 match flat vocab on ties, NaNs, infs, and padding" {
    const a = std.testing.allocator;
    const head_rows: usize = 640; // 5 blocks of 128: TP=4 gives 256 + 128 + 128 + 128 (uneven); TP=2 gives 384 + 256
    const vocab: usize = 610; // 30 padding columns on the last rank, poisoned with NaN and +inf
    const n_rows: usize = 7;
    const flat = try a.alloc(f32, n_rows * vocab);
    defer a.free(flat);
    for (flat, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 17)) - 8)) * 0.25;
    // Row 0: unique max on rank 0; Row 1: unique max on rank 3 at vocab - 1
    flat[0 * vocab + 42] = 99.0;
    flat[1 * vocab + vocab - 1] = 123.5;
    // Row 2: cross-rank exact tie across ranks 0, 1, 2, 3 -> lowest id (rank 0 col 10) must win
    for ([_]usize{ 10, 260, 400, 550 }) |c| flat[2 * vocab + c] = 50.0;
    // Row 3: cross-rank tie between ranks 1 and 3 -> lowest id (rank 1 col 300) must win
    for ([_]usize{ 300, 580 }) |c| flat[3 * vocab + c] = 75.0;
    // Row 4: NaN on rank 2 beats +inf on rank 0
    flat[4 * vocab + 5] = std.math.inf(f32);
    flat[4 * vocab + 412] = std.math.nan(f32);
    // Row 5: multiple NaNs on ranks 1 and 3 -> lowest id NaN (rank 1 col 271) wins
    flat[5 * vocab + 271] = std.math.nan(f32);
    flat[5 * vocab + 590] = std.math.nan(f32);
    // Row 6: all -inf -> token 0 wins
    @memset(flat[6 * vocab ..][0..vocab], -std.math.inf(f32));

    var got_w2: [n_rows]i32 = undefined;
    var got_w4: [n_rows]i32 = undefined;
    for ([_]usize{ 2, 4 }) |world| {
        const hl = fwd.Model.headLayout(head_rows, world, n_rows);
        const recv = try a.alloc(f32, world * hl.part);
        defer a.free(recv);
        @memset(recv, std.math.nan(f32)); // poison every padding slot past vocab and past wr
        for (0..n_rows) |r| {
            for (0..world) |rk| {
                const sl = hl.slice(rk);
                const lim = @min(vocab -| sl.lo, sl.width);
                for (0..lim) |lc| recv[sl.offset + r * sl.width + lc] = flat[r * vocab + sl.lo + lc];
            }
            const id = argmaxShardsModel(recv, hl, r, vocab);
            try std.testing.expectEqual(argmaxFlatRef(flat[r * vocab ..][0..vocab]), id);
            if (world == 2) got_w2[r] = id else got_w4[r] = id;
        }
    }
    try std.testing.expectEqualSlices(i32, &got_w2, &got_w4);
    try std.testing.expectEqualSlices(i32, &.{ 42, @intCast(vocab - 1), 10, 300, 412, 271, 0 }, &got_w4);
}

test "fabric/tp 4-Spark RoCE relay config agrees across all 4 ranks and fits Muse Spark EXL3 TP=4 shapes" {
    var digests: [4][32]u8 = undefined;
    inline for (.{ "0", "1", "2", "3" }, 0..) |rk_str, rk| {
        const get = struct {
            fn f(name: []const u8) ?[]const u8 {
                if (std.mem.eql(u8, name, "TF_TP_WORLD")) return "4";
                if (std.mem.eql(u8, name, "TF_TP_RANK")) return rk_str;
                if (std.mem.eql(u8, name, "TF_COMM_BACKEND")) return "roce";
                if (std.mem.eql(u8, name, "TF_TP_ROCE_RELAY")) return "1";
                return null;
            }
        }.f;
        const cfg = (try tp.Config.parse(get)).resolved();
        try std.testing.expectEqual(@as(u32, 4), cfg.world);
        try std.testing.expectEqual(@as(u32, @intCast(rk)), cfg.rank);
        try std.testing.expectEqual(tp.config.Backend.roce, cfg.backend);
        try std.testing.expect(cfg.roce_relay);
        try config.admit(121, cfg.world);
        digests[rk] = cfg.digest();
    }
    for (1..4) |rk| try std.testing.expectEqualSlices(u8, &digests[0], &digests[rk]);

    // Verify every TP=4 EXL3 target & DFlash2 matrix shape has a valid split plan and prompt scratch sizing.
    const tp4_shapes = [_][2]usize{
        .{ 8192, 2048 },  .{ 8192, 256 },   .{ 2048, 8192 },  .{ 8192, 1024 }, .{ 1024, 8192 },
        .{ 8192, 50560 }, .{ 8192, 50432 }, .{ 40960, 2048 }, .{ 8192, 7168 }, .{ 7168, 8192 },
    };
    for (tp4_shapes) |sh| {
        const p = exl3.plan(sh[0], sh[1]);
        try std.testing.expect(p[0] >= 1 and (p[1] == 4 or p[1] == 8));
        try std.testing.expectEqual(@as(usize, 0), (sh[0] / 16) % (p[0] * p[1]));
    }
    try std.testing.expectEqual(@as(u32, 4), try cuda.exl3_experts.plan(4096, 1024, true));
    try std.testing.expectEqual(@as(u32, 1), try cuda.exl3_experts.plan(1024, 4096, false));
    var fake_e: exl3.Experts = undefined;
    fake_e.dims = 4096;
    fake_e.width = 1024;
    fake_e.count = 256;
    const b2 = try prompt_.expertBytes(fake_e, prompt_.EWIN, 8, 2, prompt_.CAP * 8192);
    const b4 = try prompt_.expertBytes(fake_e, prompt_.EWIN, 8, 4, prompt_.CAP * 8192);
    try std.testing.expectEqual(@as(usize, 4 * prompt_.EWIN * 8 * 4096 * 4), b4[1]);
    try std.testing.expectEqual(2 * b2[1], b4[1]);
    const dcfg = try dc.DConfig.parse(std.testing.allocator, dc.fixture);
    const dv4 = try dcfg.rankView(4);
    try std.testing.expectEqual(@as(usize, 16), dv4.heads);
    try std.testing.expectEqual(@as(usize, 2), dv4.kv_heads);
    try std.testing.expectEqual(@as(usize, 7168), dv4.inter);
}

test "muse_spark TP=4 glue resolution: TP=1/2 skips TP=4 symbols for older fatbins while TP=4 requires both" {
    const Fake = struct {
        var has_argmax_n: bool = false;
        var has_fold: bool = false;
        var lookups: usize = 0;

        fn getFn(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
            lookups += 1;
            const s = std.mem.span(name);
            if (std.mem.eql(u8, s, "muse_argmax_n")) {
                if (!has_argmax_n) return cuda.abi.error_not_found;
                out.* = @ptrFromInt(0x101);
                return cuda.abi.success;
            }
            if (std.mem.eql(u8, s, "muse_parts_fold")) {
                if (!has_fold) return cuda.abi.error_not_found;
                out.* = @ptrFromInt(0x102);
                return cuda.abi.success;
            }
            return cuda.abi.error_not_found;
        }

        fn errName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "CUDA_ERROR_NOT_FOUND";
            return cuda.abi.success;
        }

        fn errStr(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "named symbol not found";
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuModuleGetFunction = Fake.getFn;
    d.api.cuGetErrorName = Fake.errName;
    d.api.cuGetErrorString = Fake.errStr;
    const mod: cuda.Module = .{ .d = &d, .handle = @ptrFromInt(0x55) };

    // Older fatbin without TP=4 symbols: TP=1 and TP=2 succeed with zero TP=4 lookups.
    Fake.has_argmax_n = false;
    Fake.has_fold = false;
    Fake.lookups = 0;
    for ([_]usize{ 1, 2 }) |world| {
        const got = try fwd.Model.resolveTp4Glue(mod, world);
        try std.testing.expect(got.argmax_n == null);
        try std.testing.expect(got.fold == null);
    }
    try std.testing.expectEqual(@as(usize, 0), Fake.lookups);

    // TP=4 fails closed if either symbol is absent from the fatbin.
    try std.testing.expectError(error.MissingTp4Kernel, fwd.Model.resolveTp4Glue(mod, 4));
    Fake.has_argmax_n = true;
    try std.testing.expectError(error.MissingTp4Kernel, fwd.Model.resolveTp4Glue(mod, 4));

    // TP=4 succeeds once both symbols exist.
    Fake.has_fold = true;
    const tp4 = try fwd.Model.resolveTp4Glue(mod, 4);
    try std.testing.expectEqual(@as(cuda.abi.Function, @ptrFromInt(0x101)), tp4.argmax_n.?.handle);
    try std.testing.expectEqual(@as(cuda.abi.Function, @ptrFromInt(0x102)), tp4.fold.?.handle);

    // Calling foldParts without a resolved TP=4 fold function fails closed instead of panicking.
    var fake_w: @import("load.zig").Weights = undefined;
    fake_w.world = 4;
    var fake_m: fwd.Model = undefined;
    fake_m.w = &fake_w;
    fake_m.f_fold = null;
    const fake_s: cuda.Stream = .{ .d = &d, .handle = null };
    try std.testing.expectError(error.MissingTp4Kernel, fake_m.foldParts(fake_s, 0x1000, 16));
}
