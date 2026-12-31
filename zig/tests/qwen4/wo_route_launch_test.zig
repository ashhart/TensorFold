//! TF_WO_* selection under the recording Metal device: symbols, grids, missing-pipeline fallback and precedence.
const std = @import("std");
const metal = @import("metal");
const wo = @import("core").weight_only;
const M = @import("metal_projection");
const T = std.testing;

const main_text = @embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal");
const opt_text = @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal");

const fast: M.Policy = .{ .bf16_fast = true, .affine_fast = true };
const flat: M.Policy = .{ .bf16_fast = true, .bf16_tiled = false, .affine_fast = true, .affine_tiled = false };
const sg: M.Policy = .{ .bf16_fast = true, .bf16_sg = true, .affine_fast = true, .affine_sg = true };
const deep4: M.Policy = .{ .bf16_fast = true, .affine_fast = true, .affine_deepk_4r = true };
const all: M.Policy = .{ .bf16_fast = true, .bf16_sg = true, .affine_fast = true, .affine_sg = true, .affine_sg64 = true, .affine_deepk_4r = true };

fn load(a: std.mem.Allocator, with_opt: bool, opts: M.Options) !M.Kernels {
    const t = try M.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), if (with_opt) main_text ++ opt_text else main_text, false);
    defer a.free(t);
    return M.Kernels.loadWithOptions(.{}, t, false, opts);
}

const Case = struct { policy: M.Policy, format: wo.Format, rows: usize, n: usize, k: usize, want: []const u8, gx: usize, gy: usize, threads: usize };

/// Encodes one projection and checks the launched symbol, grid and threadgroup, and that `selection` agrees.
fn check(a: std.mem.Allocator, k: *const M.Kernels, c: Case) !void {
    const w_len = switch (c.format) {
        .bf16 => c.n * c.k * 2,
        .mlx8 => c.n * c.k,
        else => c.n * c.k / 2,
    };
    const sb_len = if (c.format == .bf16) 0 else c.n * (c.k / 64) * 2;
    const x = try a.alignedAlloc(u8, .@"16", c.rows * c.k * 2);
    defer a.free(x);
    const w = try a.alignedAlloc(u8, .@"16", w_len);
    defer a.free(w);
    const sb = try a.alignedAlloc(u8, .@"16", @max(16, sb_len));
    defer a.free(sb);
    const out = try a.alignedAlloc(u8, .@"16", c.rows * c.n * 2);
    defer a.free(out);
    @memset(x, 0);
    @memset(w, 0);
    @memset(sb, 0);
    const p: wo.Params = .{ .rows = @intCast(c.rows), .n = @intCast(c.n), .k = @intCast(c.k), .format = c.format, .group = 64, .scale_kind = .bf16 };
    const xv: M.View = .{ .buffer = .{ .bytes = x }, .len = x.len };
    const wv: M.View = .{ .buffer = .{ .bytes = w }, .len = w.len };
    const sv: M.View = .{ .buffer = .{ .bytes = sb }, .len = sb_len };
    const ov: M.View = .{ .buffer = .{ .bytes = out }, .len = out.len };
    const picked = try k.selection(p, xv, wv, sv, sv, ov);
    try k.encode(.{}, p, xv, wv, sv, sv, ov);
    // "tf_wo_fast_" stands for any kernel of the older TF_QWEN4_FAST_PROJ path.
    if (std.mem.eql(u8, c.want, "tf_wo_fast_")) try T.expect(std.mem.startsWith(u8, metal.picked, c.want)) else try T.expectEqualStrings(c.want, metal.picked);
    if (picked) |pk| {
        try T.expect(std.mem.endsWith(u8, c.want, @tagName(pk.kind)));
        try T.expectEqual(c.gx, metal.groups.width);
        try T.expectEqual(c.gy, metal.groups.height);
        try T.expectEqual(c.threads, metal.threads.width);
    } else try T.expect(!std.mem.startsWith(u8, c.want, "tf_wo_") or std.mem.startsWith(u8, c.want, "tf_wo_fast_"));
}

const cases = [_]Case{
    .{ .policy = fast, .format = .bf16, .rows = 1, .n = 512, .k = 2048, .want = "tf_wo_bf16_gemv_deepk", .gx = 512, .gy = 1, .threads = 256 },
    .{ .policy = fast, .format = .bf16, .rows = 4, .n = 512, .k = 2048, .want = "tf_wo_bf16_gemm_deepk_4r", .gx = 512, .gy = 1, .threads = 256 },
    .{ .policy = fast, .format = .bf16, .rows = 4, .n = 40, .k = 2048, .want = "tf_wo_bf16_gemv_deepk", .gx = 40, .gy = 4, .threads = 256 },
    .{ .policy = fast, .format = .bf16, .rows = 5, .n = 600, .k = 512, .want = "tf_wo_bf16_gemm_wide_4r", .gx = 38, .gy = 2, .threads = 128 },
    .{ .policy = fast, .format = .bf16, .rows = 32, .n = 600, .k = 512, .want = "tf_wo_bf16_gemm_wide_4r", .gx = 38, .gy = 8, .threads = 128 },
    .{ .policy = flat, .format = .bf16, .rows = 5, .n = 600, .k = 512, .want = "tf_wo_bf16_gemv_wide", .gx = 38, .gy = 5, .threads = 128 },
    .{ .policy = flat, .format = .bf16, .rows = 4, .n = 512, .k = 2048, .want = "tf_wo_bf16_gemv_deepk", .gx = 512, .gy = 4, .threads = 256 },
    .{ .policy = sg, .format = .bf16, .rows = 16, .n = 512, .k = 2048, .want = "tf_wo_bf16_gemm_sg", .gx = 8, .gy = 1, .threads = 128 },
    .{ .policy = sg, .format = .bf16, .rows = 32, .n = 600, .k = 512, .want = "tf_wo_bf16_gemm_sg32", .gx = 10, .gy = 1, .threads = 128 },
    .{ .policy = sg, .format = .bf16, .rows = 9, .n = 600, .k = 512, .want = "tf_wo_bf16_gemm_wide_4r", .gx = 38, .gy = 3, .threads = 128 },
    .{ .policy = fast, .format = .mlx8, .rows = 1, .n = 512, .k = 2048, .want = "tf_wo_mlx8_gemv_deepk", .gx = 512, .gy = 1, .threads = 256 },
    .{ .policy = fast, .format = .mlx4, .rows = 1, .n = 600, .k = 2048, .want = "tf_wo_mlx4_gemv_wide", .gx = 38, .gy = 1, .threads = 128 },
    .{ .policy = fast, .format = .mlx8, .rows = 9, .n = 512, .k = 2048, .want = "tf_wo_mlx8_gemm_wide_4r", .gx = 32, .gy = 3, .threads = 128 },
    .{ .policy = deep4, .format = .mlx8, .rows = 4, .n = 256, .k = 8192, .want = "tf_wo_mlx8_gemm_deepk_4r", .gx = 256, .gy = 1, .threads = 256 },
    .{ .policy = deep4, .format = .mlx8, .rows = 9, .n = 512, .k = 2048, .want = "tf_wo_mlx8_gemm_deepk_4r", .gx = 512, .gy = 3, .threads = 256 },
    .{ .policy = deep4, .format = .mlx4, .rows = 4, .n = 256, .k = 8192, .want = "tf_wo_mlx4_gemm_deepk_4r", .gx = 256, .gy = 1, .threads = 256 },
    .{ .policy = deep4, .format = .mlx4, .rows = 5, .n = 512, .k = 2048, .want = "tf_wo_mlx4_gemm_deepk_4r", .gx = 512, .gy = 2, .threads = 256 },
    .{ .policy = deep4, .format = .mlx4, .rows = 4, .n = 40, .k = 2048, .want = "tf_wo_mlx4_gemm_wide_4r", .gx = 3, .gy = 1, .threads = 128 },
    .{ .policy = deep4, .format = .mlx8, .rows = 4, .n = 600, .k = 2048, .want = "tf_wo_mlx8_gemm_wide_4r", .gx = 38, .gy = 1, .threads = 128 },
    .{ .policy = flat, .format = .mlx4, .rows = 9, .n = 512, .k = 2048, .want = "tf_wo_mlx4_gemv_wide", .gx = 32, .gy = 9, .threads = 128 },
    .{ .policy = all, .format = .mlx4, .rows = 1, .n = 512, .k = 2048, .want = "tf_wo_mlx4_gemv_deepk", .gx = 512, .gy = 1, .threads = 256 },
    .{ .policy = all, .format = .mlx8, .rows = 16, .n = 136, .k = 1024, .want = "tf_wo_mlx8_gemm_sg", .gx = 3, .gy = 1, .threads = 128 },
    .{ .policy = all, .format = .mlx4, .rows = 64, .n = 512, .k = 1024, .want = "tf_wo_mlx4_gemm_sg64", .gx = 8, .gy = 1, .threads = 256 },
    .{ .policy = sg, .format = .mlx8, .rows = 64, .n = 512, .k = 1024, .want = "tf_wo_mlx8_gemm_sg32", .gx = 8, .gy = 2, .threads = 128 },
    .{ .policy = .{ .affine_fast = true }, .format = .bf16, .rows = 4, .n = 64, .k = 128, .want = "tf_weight_only_projection", .gx = 0, .gy = 0, .threads = 0 },
    .{ .policy = .{ .bf16_fast = true, .bf16_sg = true }, .format = .mlx4, .rows = 4, .n = 64, .k = 128, .want = "tf_weight_only_projection", .gx = 0, .gy = 0, .threads = 0 },
};

test "TF_WO launch: each opt-in kernel's symbol, grid and threadgroup match the selection hook" {
    const a = T.allocator;
    for (cases) |c| {
        var k = try load(a, true, .{ .wo = c.policy });
        defer k.deinit();
        check(a, &k, c) catch |e| {
            std.debug.print("case {s} rows={d} n={d} k={d} want {s}, launched {s}\n", .{ @tagName(c.format), c.rows, c.n, c.k, c.want, metal.picked });
            return e;
        };
    }
    try T.expectEqual(@as(usize, 0), metal.live);
}

test "TF_WO launch: a missing or narrow pipeline falls to the next candidate, and the older fast path keeps precedence" {
    const a = T.allocator;
    metal.refuse = "tf_wo_bf16_gemm_sg32";
    var no32 = try load(a, true, .{ .wo = sg });
    metal.refuse = null;
    try T.expect(!no32.have.contains(.bf16_gemm_sg32));
    try check(a, &no32, .{ .policy = sg, .format = .bf16, .rows = 32, .n = 600, .k = 512, .want = "tf_wo_bf16_gemm_sg", .gx = 10, .gy = 2, .threads = 128 });
    no32.deinit();
    metal.narrow = "tf_wo_bf16_gemv_deepk";
    var thin = try load(a, true, .{ .wo = fast });
    metal.narrow = null;
    try T.expect(!thin.have.contains(.bf16_gemv_deepk));
    try check(a, &thin, .{ .policy = fast, .format = .bf16, .rows = 1, .n = 512, .k = 2048, .want = "tf_wo_bf16_gemv_wide", .gx = 32, .gy = 1, .threads = 128 });
    thin.deinit();
    var bare = try load(a, false, .{ .wo = all });
    try T.expectEqual(@as(usize, 0), bare.have.count());
    try check(a, &bare, .{ .policy = all, .format = .bf16, .rows = 4, .n = 64, .k = 128, .want = "tf_weight_only_projection", .gx = 0, .gy = 0, .threads = 0 });
    bare.deinit();
    var older = try load(a, true, .{ .fast = true, .wo = all });
    try check(a, &older, .{ .policy = all, .format = .bf16, .rows = 4, .n = 64, .k = 128, .want = "tf_wo_fast_", .gx = 0, .gy = 0, .threads = 0 });
    older.deinit();
    try T.expectEqual(@as(usize, 0), metal.live);
}

test "TF_WO launch: each policy attempts exactly the pipelines it can select" {
    const a = T.allocator;
    const Want = struct { policy: M.Policy, count: usize };
    for ([_]Want{
        .{ .policy = .{}, .count = 0 },
        .{ .policy = .{ .bf16_sg = true, .bf16_tiled = false, .affine_sg = true, .affine_sg64 = true, .affine_deepk_4r = true }, .count = 0 },
        .{ .policy = fast, .count = 10 },
        .{ .policy = flat, .count = 6 },
        .{ .policy = sg, .count = 16 },
        .{ .policy = deep4, .count = 12 },
        .{ .policy = all, .count = 20 },
        .{ .policy = .{ .affine_fast = true, .affine_sg = true, .affine_sg64 = true }, .count = 12 },
        .{ .policy = .{ .affine_fast = true, .affine_tiled = false, .affine_deepk_4r = true }, .count = 4 },
    }) |c| {
        metal.attempt_count = 0;
        var k = try load(a, true, .{ .wo = c.policy });
        try T.expectEqual(1 + c.count, metal.attempt_count);
        try T.expectEqual(c.count, k.have.count());
        for (metal.attempts[1..metal.attempt_count]) |name| try T.expect(std.mem.startsWith(u8, name, "tf_wo_"));
        k.deinit();
    }
    try T.expectEqual(@as(usize, 0), metal.live);
}

test "TF_WO launch: the strict reader takes exactly 0 or 1 for each setting and keeps the defaults when unset" {
    const Env = struct {
        name: []const u8,
        raw: []const u8,
        pub fn get(e: @This(), name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, e.name, name)) e.raw else null;
        }
    };
    try T.expectEqual(M.Policy{}, try M.policyFrom(Env{ .name = "", .raw = "" }));
    const names = [_][]const u8{ "TF_WO_BF16_FAST", "TF_WO_BF16_TILED", "TF_WO_BF16_SG", "TF_WO_MLX8_FAST", "TF_WO_MLX8_TILED", "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64", "TF_WO_MLX8_DEEPK_4R", "TF_WO_SPLIT" };
    inline for (@typeInfo(M.Policy).@"struct".field_names, names) |field, name| {
        for ([_][]const u8{ "0", "1" }) |raw| {
            const got = try M.policyFrom(Env{ .name = name, .raw = raw });
            var want: M.Policy = .{};
            @field(want, field) = raw[0] == '1';
            try T.expectEqual(want, got);
        }
        for ([_][]const u8{ "", " ", "\t", " 0", "1 ", "01", "yes", "no", "true", "off", "2", "-1" }) |raw| {
            try T.expectError(error.InvalidEnvironment, M.policyFrom(Env{ .name = name, .raw = raw }));
        }
    }
    try T.expect(!(M.Policy{ .bf16_sg = true, .affine_sg = true, .affine_sg64 = true, .affine_deepk_4r = true, .bf16_tiled = false }).any());
}

test "TF_WO launch: the reader refuses TF_WO_SPLIT beside an active SG setting and takes it beside the rest" {
    const Env = struct {
        on: []const []const u8,
        pub fn get(e: @This(), name: [:0]const u8) ?[]const u8 {
            for (e.on) |v| if (std.mem.eql(u8, v, name)) return "1";
            return null;
        }
    };
    for ([_][]const []const u8{
        &.{ "TF_WO_SPLIT", "TF_WO_BF16_FAST", "TF_WO_BF16_SG" },
        &.{ "TF_WO_SPLIT", "TF_WO_MLX8_FAST", "TF_WO_MLX8_SG" },
        &.{ "TF_WO_SPLIT", "TF_WO_MLX8_FAST", "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64" },
    }) |on| try T.expectError(error.InvalidEnvironment, M.policyFrom(Env{ .on = on }));
    for ([_][]const []const u8{
        &.{ "TF_WO_SPLIT", "TF_WO_BF16_FAST", "TF_WO_MLX8_FAST" },
        // SG settings do nothing without their FAST parent.
        &.{ "TF_WO_SPLIT", "TF_WO_BF16_SG", "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64" },
    }) |on| try T.expect((try M.policyFrom(Env{ .on = on })).split);
}
