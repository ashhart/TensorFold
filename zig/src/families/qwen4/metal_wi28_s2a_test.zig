//! Host contracts, ABI checks, CPU FP32 parity, NaN/Inf fail-closed, and exhaustive OOM tests for WI-28 Slice 2A.
const std = @import("std");
const router = @import("metal_fused_router.zig");
const lm_head = @import("metal_lm_head_argmax.zig");
const metal_control = @import("metal_control.zig");
const env = @import("sys").environment;
const t = std.testing;

const FakeMetal = struct {
    var libs_live: usize = 0;
    var pipes_live: usize = 0;
    var calls: usize = 0;
    var fail_pipe: ?usize = null;
    var narrow_pipe: ?usize = null;
    var bad_simd: ?usize = null;

    pub const Size = struct {
        w: usize,
        h: usize,
        d: usize,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .w = w, .h = h, .d = d };
        }
    };

    pub const Device = struct {};
    pub const Buffer = struct { id: usize };

    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };

    pub const Library = struct {
        text: []const u8,
        pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) !Library {
            libs_live += 1;
            return .{ .text = text };
        }
        pub fn deinit(_: Library) void {
            libs_live -= 1;
        }
    };

    pub const Pipeline = struct {
        name: []const u8,
        threads: usize,
        simd: usize,
        pub fn init(_: Device, lib: Library, name: []const u8, _: bool) !Pipeline {
            const idx = calls;
            calls += 1;
            if (std.mem.indexOf(u8, lib.text, name) == null) return error.MissingSymbol;
            if (fail_pipe == idx) return error.PipelineFailed;
            pipes_live += 1;
            return .{
                .name = name,
                .threads = if (narrow_pipe == idx) 16 else 1024,
                .simd = if (bad_simd == idx) 16 else 32,
            };
        }
        pub fn maxThreads(p: Pipeline) usize {
            return p.threads;
        }
        pub fn simdWidth(p: Pipeline) usize {
            return p.simd;
        }
        pub fn deinit(_: Pipeline) void {
            pipes_live -= 1;
        }
    };

    pub const Dispatch = struct {
        pipe: []const u8,
        slots: u32,
        groups: Size,
        threads: Size,
    };

    pub const ComputeEncoder = struct {
        log: *std.ArrayList(Dispatch),
        a: std.mem.Allocator,
        cur_pipe: *[]const u8,
        cur_slots: *u32,
        barriers: *usize,

        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.cur_pipe.* = p.name;
            e.cur_slots.* = 0;
        }
        pub fn setBuffer(e: ComputeEncoder, _: Buffer, _: usize, slot: usize) void {
            e.cur_slots.* |= @as(u32, 1) << @intCast(slot);
        }
        pub fn setBytes(e: ComputeEncoder, _: []const u8, slot: usize) void {
            e.cur_slots.* |= @as(u32, 1) << @intCast(slot);
        }
        pub fn dispatchGroups(e: ComputeEncoder, g: Size, th: Size) void {
            e.log.append(e.a, .{
                .pipe = e.cur_pipe.*,
                .slots = e.cur_slots.*,
                .groups = g,
                .threads = th,
            }) catch unreachable;
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.barriers.* += 1;
        }
    };

    fn reset() void {
        libs_live = 0;
        pipes_live = 0;
        calls = 0;
        fail_pipe = null;
        narrow_pipe = null;
        bad_simd = null;
    }
};

fn declaredSlots(source: []const u8, kernel: []const u8) !u32 {
    const start = std.mem.indexOf(u8, source, kernel) orelse return error.MissingKernel;
    const body = std.mem.indexOfScalarPos(u8, source, start, '{') orelse return error.MalformedKernel;
    const sig = source[start..body];
    var mask: u32 = 0;
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, sig, at, "[[buffer(")) |pos| {
        const end = std.mem.indexOfScalarPos(u8, sig, pos + 9, ')') orelse return error.MalformedKernel;
        const slot = try std.fmt.parseInt(u5, sig[pos + 9 .. end], 10);
        mask |= @as(u32, 1) << slot;
        at = end + 1;
    }
    return mask;
}

fn randBf16(rng: std.Random, scale: f32) u16 {
    const v: f32 = (@as(f32, @floatFromInt(rng.intRangeAtMost(i16, -64, 64))) / 32.0) * scale;
    return router.f32ToBf16(v);
}

fn expectBf16Exact(want: u16, got: u16) !void {
    const wf = router.bf16ToF32(want);
    const gf = router.bf16ToF32(got);
    if (std.math.isNan(wf) and std.math.isNan(gf)) return;
    try t.expectEqual(want, got);
}

fn assertRouterParity(
    x: []const u16,
    rw: []const u16,
    sw: ?[]const u16,
    rows: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
) !void {
    const ref_picks = try t.allocator.alloc(i32, rows * top_k);
    defer t.allocator.free(ref_picks);
    const got_picks = try t.allocator.alloc(i32, rows * top_k);
    defer t.allocator.free(got_picks);
    const ref_w = try t.allocator.alloc(u16, rows * top_k);
    defer t.allocator.free(ref_w);
    const got_w = try t.allocator.alloc(u16, rows * top_k);
    defer t.allocator.free(got_w);
    const ref_sg = if (sw != null) try t.allocator.alloc(u16, rows) else null;
    defer if (ref_sg) |b| t.allocator.free(b);
    const got_sg = if (sw != null) try t.allocator.alloc(u16, rows) else null;
    defer if (got_sg) |b| t.allocator.free(b);

    try router.refUnfusedRoute(t.allocator, x, rw, sw, rows, hidden, experts, top_k, ref_picks, ref_w, ref_sg);
    try router.simFusedRouter(t.allocator, x, rw, sw, rows, hidden, experts, top_k, got_picks, got_w, got_sg);

    try t.expectEqualSlices(i32, ref_picks, got_picks);
    for (ref_w, got_w) |a_w, b_w| try expectBf16Exact(a_w, b_w);
    if (ref_sg) |rsg| {
        for (rsg, got_sg.?) |a_g, b_g| try expectBf16Exact(a_g, b_g);
    }
}

test "Qwen4 WI-28 S2A fused router: shader contract, TG SRAM, opt-in gate, and pipeline lifecycle" {
    try metal_control.audit(router.source);
    try t.expect(std.mem.indexOf(u8, router.source, "threadgroup uint4 xs[256];") != null);
    try t.expect(std.mem.indexOf(u8, router.source, "q4_fused_router_bitonic32") != null);
    try t.expectEqual(@as(usize, 5120), router.tg_memory_bytes);

    if (@import("sys").getenv(router.switch_name) == null) try t.expect(!try router.requested());
    try t.expect(!env.rule(router.switch_name).blank_default);
    try t.expectEqual(false, try env.value(bool, router.switch_name, null, false));
    try t.expectEqual(false, try env.value(bool, router.switch_name, "0", false));
    try t.expectEqual(true, try env.value(bool, router.switch_name, "1", false));
    const MetalFix = struct {
        raw: ?[]const u8,
        pub fn get(f: @This(), k: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, k, router.switch_name)) f.raw else null;
        }
    };
    for ([_][]const u8{ "", " ", "true", "2", "yes" }) |bad| {
        try t.expectError(error.InvalidEnvironment, env.value(bool, router.switch_name, bad, false));
        const why = (try env.refusal(t.allocator, MetalFix{ .raw = bad }, .{ .metal = true })).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, router.switch_name) != null);
    }

    const P = router.Pipes(FakeMetal);
    for (0..2) |k| {
        FakeMetal.reset();
        FakeMetal.fail_pipe = k;
        try t.expectError(error.PipelineFailed, P.load(.{}));
        try t.expectEqual(@as(usize, 0), FakeMetal.pipes_live);
        try t.expectEqual(@as(usize, 0), FakeMetal.libs_live);
        FakeMetal.reset();
        FakeMetal.narrow_pipe = k;
        try t.expectError(error.Qwen4RouteThreadLimit, P.load(.{}));
        try t.expectEqual(@as(usize, 0), FakeMetal.pipes_live);
        FakeMetal.reset();
        FakeMetal.bad_simd = k;
        try t.expectError(error.Qwen4RouteThreadLimit, P.load(.{}));
        try t.expectEqual(@as(usize, 0), FakeMetal.pipes_live);
    }

    FakeMetal.reset();
    var pipes = try P.load(.{});
    defer pipes.deinit();
    var log: std.ArrayList(FakeMetal.Dispatch) = .empty;
    defer log.deinit(t.allocator);
    var cur_pipe: []const u8 = "";
    var cur_slots: u32 = 0;
    var barriers: usize = 0;
    const enc: FakeMetal.ComputeEncoder = .{
        .log = &log,
        .a = t.allocator,
        .cur_pipe = &cur_pipe,
        .cur_slots = &cur_slots,
        .barriers = &barriers,
    };
    const b: FakeMetal.Buffer = .{ .id = 1 };
    const p1 = try router.plan(1, 2048, 256, 8, true, 0, 0, 0);
    pipes.encode(enc, p1, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, true);
    const p4 = try router.plan(4, 2048, 256, 8, false, 0, 0, 2);
    pipes.encode(enc, p4, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, false);

    try t.expectEqual(@as(usize, 2), log.items.len);
    try t.expectEqual(@as(usize, 1), barriers);
    try t.expectEqualStrings(router.kernel_r1, log.items[0].pipe);
    try t.expectEqual(FakeMetal.Size.of(1, 1, 1), log.items[0].groups);
    try t.expectEqual(FakeMetal.Size.of(256, 1, 1), log.items[0].threads);
    try t.expectEqual(try declaredSlots(router.source, router.kernel_r1), log.items[0].slots);
    try t.expectEqualStrings(router.kernel_m, log.items[1].pipe);
    try t.expectEqual(FakeMetal.Size.of(4, 1, 1), log.items[1].groups);
    try t.expectEqual(try declaredSlots(router.source, router.kernel_m), log.items[1].slots);

    try t.expectError(error.Qwen4RouterShape, router.plan(0, 2048, 256, 8, true, 0, 0, 0));
    try t.expectError(error.Qwen4RouterShape, router.plan(1, 2056, 256, 8, true, 0, 0, 0));
    try t.expectError(error.Qwen4RouterShape, router.plan(1, 12, 256, 8, true, 0, 0, 0));
    try t.expectError(error.Qwen4RouterShape, router.plan(1, 64, 257, 8, true, 0, 0, 0));
    try t.expectError(error.Qwen4RouterShape, router.plan(1, 64, 4, 8, true, 0, 0, 0));
    try t.expectError(error.Qwen4RouterAlignment, router.plan(1, 64, 16, 4, true, 2, 0, 0));
    try t.expectError(error.Qwen4RouterAlignment, router.plan(1, 64, 16, 4, true, 0, 0, 4));
}

test "Qwen4 WI-28 S2A fused router: 0-ULP CPU FP32 parity across normal, near-tie, exact-tie, negative, and NaN" {
    var prng = std.Random.DefaultPrng.init(0x2852A001);
    const rng = prng.random();

    // Case 1: Normal Qwen4-2048 single-row and multi-row random vectors with shared gate.
    {
        const rows: usize = 2;
        const hidden: usize = 2048;
        const experts: usize = 256;
        const x = try t.allocator.alloc(u16, rows * hidden);
        defer t.allocator.free(x);
        const rw = try t.allocator.alloc(u16, experts * hidden);
        defer t.allocator.free(rw);
        const sw = try t.allocator.alloc(u16, hidden);
        defer t.allocator.free(sw);
        for (x) |*v| v.* = randBf16(rng, 1.0);
        for (rw) |*v| v.* = randBf16(rng, 0.25);
        for (sw) |*v| v.* = randBf16(rng, 0.5);
        try assertRouterParity(x[0..hidden], rw, sw, 1, hidden, experts, 8);
        try assertRouterParity(x, rw, sw, rows, hidden, experts, 8);
    }

    // Case 2: Adversarial 1-ULP near-ties, multi-way exact ties across simdgroups, negative logits, and NaN/Inf.
    const hidden: usize = 64;
    const experts: usize = 256;
    const x = try t.allocator.alloc(u16, hidden);
    defer t.allocator.free(x);
    const rw = try t.allocator.alloc(u16, experts * hidden);
    defer t.allocator.free(rw);
    const sw = try t.allocator.alloc(u16, hidden);
    defer t.allocator.free(sw);
    @memset(x, 0);
    @memset(sw, 0);
    x[0] = router.f32ToBf16(1.0);
    sw[0] = router.f32ToBf16(-1.75);

    // Subcase 2a: Adversarial 1-BF16-ULP near-ties at the top-8 boundary across all 8 simdgroups.
    @memset(rw, 0);
    for (0..experts) |e| {
        const base: u16 = 0x3f80;
        const delta: u16 = if (e % 32 == 31) 3 else if (e % 32 == 15) 2 else if (e % 32 == 7) 1 else 0;
        rw[e * hidden] = base + delta;
    }
    try assertRouterParity(x, rw, sw, 1, hidden, experts, 8);

    // Subcase 2b: Exact ties (all +0.0/-0.0 and 16-way tie crossing top_k=8 -> lowest expert IDs win).
    @memset(rw, 0);
    for (0..experts) |e| rw[e * hidden] = if ((e & 1) == 0) 0x0000 else 0x8000;
    try assertRouterParity(x, rw, sw, 1, hidden, experts, 8);
    for (0..experts) |e| {
        rw[e * hidden] = if (e % 16 == 5) router.f32ToBf16(2.5) else router.f32ToBf16(-5.0);
    }
    try assertRouterParity(x, rw, sw, 1, hidden, experts, 8);

    // Subcase 2c: All-negative logits (tests exp(v - hi) stability and exact BF16 renormalization).
    for (0..experts) |e| {
        const neg: f32 = -10.0 - @as(f32, @floatFromInt((e * 17) % 256)) * 0.5;
        rw[e * hidden] = router.f32ToBf16(neg);
    }
    try assertRouterParity(x, rw, sw, 1, hidden, experts, 8);

    // Subcase 2d: Non-finite NaN at high and low indices + +Inf + all -Inf.
    rw[255 * hidden] = 0x7fc0;
    rw[3 * hidden] = 0x7fc0;
    rw[71 * hidden] = 0x7f80;
    try assertRouterParity(x, rw, sw, 1, hidden, experts, 8);
    for (0..experts) |e| rw[e * hidden] = 0xff80;
    try assertRouterParity(x, rw, sw, 1, hidden, experts, 8);

    // Subcase 2e: Non-power-of-two experts (1, 17, 65, 255) and top_k (1, 4, 16) without shared gate.
    for ([_][2]usize{ .{ 1, 1 }, .{ 17, 4 }, .{ 17, 16 }, .{ 65, 8 }, .{ 255, 8 } }) |spec| {
        const n_e = spec[0];
        const tk = spec[1];
        for (0..n_e * hidden) |i| rw[i] = randBf16(rng, 0.5);
        try assertRouterParity(x, rw[0 .. n_e * hidden], null, 1, hidden, n_e, tk);
    }
}

test "Qwen4 WI-28 S2A fused router: exhaustive OOM fails cleanly with zero leaks" {
    var x: [64]u16 = @splat(0x3f80);
    var rw: [16 * 64]u16 = @splat(0x3c00);
    var sw: [64]u16 = @splat(0x3e00);
    var picks: [4]i32 = undefined;
    var weights: [4]u16 = undefined;
    var sg: [1]u16 = undefined;
    var idx: usize = 0;
    while (idx < 16) : (idx += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = idx, .resize_fail_index = 0 });
        const res = router.simFusedRouter(failing.allocator(), &x, &rw, &sw, 1, 64, 16, 4, &picks, &weights, &sg);
        if (res) |_| break else |err| try t.expectEqual(error.OutOfMemory, err);
    }
    try t.expect(idx > 0 and idx < 16);
}

fn assertLmHeadParity(
    x: []const u16,
    w: []const u16,
    rows: usize,
    vocab: usize,
    hidden: usize,
    aligned16: bool,
    cols_per_sg: usize,
) ![]u32 {
    const ref_ids = try t.allocator.alloc(u32, rows);
    defer t.allocator.free(ref_ids);
    const got_ids = try t.allocator.alloc(u32, rows);
    errdefer t.allocator.free(got_ids);
    try lm_head.refArgmaxCpu(t.allocator, x, w, rows, vocab, hidden, aligned16, ref_ids);
    try lm_head.simPipelinedArgmax(t.allocator, x, w, rows, vocab, hidden, aligned16, cols_per_sg, got_ids);
    try t.expectEqualSlices(u32, ref_ids, got_ids);
    return got_ids;
}

test "Qwen4 WI-28 S2A lm_head argmax: zero TG SRAM contract, opt-in gate, and 2-pass encoder" {
    try metal_control.audit(lm_head.source);
    try t.expect(std.mem.indexOf(u8, lm_head.source, "threadgroup ") == null);
    try t.expect(std.mem.indexOf(u8, lm_head.source, "threadgroup_barrier") == null);
    try t.expect(std.mem.indexOf(u8, lm_head.source, "q4_lm_argmax_group(") != null);
    try t.expect(std.mem.indexOf(u8, lm_head.source, "q4_lm_argmax_reduce32(") != null);
    try t.expectEqual(@as(usize, 0), lm_head.tg_memory_bytes);

    if (@import("sys").getenv(lm_head.switch_name) == null) try t.expect(!try lm_head.requested());
    try t.expectEqual(false, try env.value(bool, lm_head.switch_name, null, false));
    try t.expectEqual(false, try env.value(bool, lm_head.switch_name, "0", false));
    try t.expectEqual(true, try env.value(bool, lm_head.switch_name, "1", false));
    try t.expectError(error.InvalidEnvironment, env.value(bool, lm_head.switch_name, "bogus", false));

    const P = lm_head.Pipes(FakeMetal);
    for (0..2) |k| {
        FakeMetal.reset();
        FakeMetal.fail_pipe = k;
        try t.expectError(error.PipelineFailed, P.load(.{}));
        try t.expectEqual(@as(usize, 0), FakeMetal.pipes_live);
        try t.expectEqual(@as(usize, 0), FakeMetal.libs_live);
        FakeMetal.reset();
        FakeMetal.narrow_pipe = k;
        try t.expectError(error.WeightOnlyThreads, P.load(.{}));
        try t.expectEqual(@as(usize, 0), FakeMetal.pipes_live);
    }

    FakeMetal.reset();
    var pipes = try P.load(.{});
    defer pipes.deinit();
    var log: std.ArrayList(FakeMetal.Dispatch) = .empty;
    defer log.deinit(t.allocator);
    var cur_pipe: []const u8 = "";
    var cur_slots: u32 = 0;
    var barriers: usize = 0;
    const enc: FakeMetal.ComputeEncoder = .{
        .log = &log,
        .a = t.allocator,
        .cur_pipe = &cur_pipe,
        .cur_slots = &cur_slots,
        .barriers = &barriers,
    };
    const b: FakeMetal.Buffer = .{ .id = 7 };
    const p = try lm_head.plan(1, 248320, 2048, 0, 0, lm_head.default_cols_per_sg);
    try t.expectEqual(@as(u32, 3880), p.args.num_parts);
    try t.expectEqual(@as(usize, 970), p.grid_x);
    try t.expectEqual(@as(u32, 1), p.args.aligned16);
    pipes.encode(enc, p, b, 0, b, 0, b, 0, b, 0);

    try t.expectEqual(@as(usize, 2), log.items.len);
    try t.expectEqual(@as(usize, 2), barriers);
    try t.expectEqualStrings(lm_head.kernel_part, log.items[0].pipe);
    try t.expectEqual(FakeMetal.Size.of(970, 1, 1), log.items[0].groups);
    try t.expectEqual(FakeMetal.Size.of(128, 1, 1), log.items[0].threads);
    try t.expectEqual(try declaredSlots(lm_head.source, lm_head.kernel_part), log.items[0].slots);
    try t.expectEqualStrings(lm_head.kernel_join, log.items[1].pipe);
    try t.expectEqual(FakeMetal.Size.of(1, 1, 1), log.items[1].groups);
    try t.expectEqual(FakeMetal.Size.of(32, 1, 1), log.items[1].threads);
    try t.expectEqual(try declaredSlots(lm_head.source, lm_head.kernel_join), log.items[1].slots);

    try t.expectError(error.Qwen4LmHeadShape, lm_head.plan(0, 100, 64, 0, 0, 64));
    try t.expectError(error.Qwen4LmHeadShape, lm_head.plan(1, 0, 64, 0, 0, 64));
    try t.expectError(error.Qwen4LmHeadShape, lm_head.plan(1, 100, 0, 0, 0, 64));
    try t.expectError(error.Qwen4LmHeadShape, lm_head.plan(1, 100, 64, 0, 0, 63));
    try t.expectError(error.Qwen4LmHeadShape, lm_head.plan(1, 100, 64, 0, 0, 1));
    try t.expectError(error.Overflow, lm_head.plan(1, 0x1_0000_0000 - 1, 0x1_0000_0000 - 1, 0, 0, 64));
}

test "Qwen4 WI-28 S2A lm_head argmax: parity on ties, NaN/Inf fail-closed, vocab tails, and multi-row" {
    var prng = std.Random.DefaultPrng.init(0x2852A002);
    const rng = prng.random();

    // Case 1: Aligned 2-stage pipelined (k=256, 512, 264 tail) and unaligned fallback across odd vocab tails.
    for ([_]usize{ 1, 2, 3, 5, 7, 63, 64, 65, 127, 129, 255, 256, 257, 513 }) |vocab| {
        for ([_]struct { k: usize, aligned: bool, cpsg: usize }{
            .{ .k = 256, .aligned = true, .cpsg = 64 },
            .{ .k = 512, .aligned = true, .cpsg = 16 },
            .{ .k = 264, .aligned = true, .cpsg = 64 },
            .{ .k = 37, .aligned = false, .cpsg = 64 },
        }) |cfg| {
            const x = try t.allocator.alloc(u16, cfg.k);
            defer t.allocator.free(x);
            const w = try t.allocator.alloc(u16, vocab * cfg.k);
            defer t.allocator.free(w);
            for (x) |*v| v.* = randBf16(rng, 1.0);
            for (w) |*v| v.* = randBf16(rng, 0.25);
            const ids = try assertLmHeadParity(x, w, 1, vocab, cfg.k, cfg.aligned, cfg.cpsg);
            defer t.allocator.free(ids);
            try lm_head.validateTokens(ids, vocab);

            // Force winner at the odd/last vocab tail element vocab - 1.
            @memset(x, 0);
            @memset(w, 0);
            x[0] = router.f32ToBf16(2.0);
            w[(vocab - 1) * cfg.k] = router.f32ToBf16(4.0);
            const tail_ids = try assertLmHeadParity(x, w, 1, vocab, cfg.k, cfg.aligned, cfg.cpsg);
            defer t.allocator.free(tail_ids);
            try t.expectEqual(@as(u32, @intCast(vocab - 1)), tail_ids[0]);
        }
    }

    // Case 2: Exact ties (dual-row pair, cross-SG, cross-TG, and -0.0 vs +0.0 -> strictly lowest index wins).
    {
        const vocab: usize = 300;
        const hidden: usize = 512;
        const x = try t.allocator.alloc(u16, hidden);
        defer t.allocator.free(x);
        const w = try t.allocator.alloc(u16, vocab * hidden);
        defer t.allocator.free(w);
        @memset(x, 0);
        @memset(w, 0);
        x[0] = router.f32ToBf16(1.0);
        for ([_]usize{ 12, 13, 64, 128, 256, 299 }) |col| w[col * hidden] = router.f32ToBf16(3.5);
        const tie_ids = try assertLmHeadParity(x, w, 1, vocab, hidden, true, 64);
        defer t.allocator.free(tie_ids);
        try t.expectEqual(@as(u32, 12), tie_ids[0]);

        // -0.0 at col 7 vs +0.0 at col 8 vs negative elsewhere -> col 7 wins.
        for (0..vocab) |col| w[col * hidden] = router.f32ToBf16(-1.0);
        w[7 * hidden] = 0x8000;
        w[8 * hidden] = 0x0000;
        const zero_ids = try assertLmHeadParity(x, w, 1, vocab, hidden, true, 64);
        defer t.allocator.free(zero_ids);
        try t.expectEqual(@as(u32, 7), zero_ids[0]);
    }

    // Case 3: NaN / +Inf / -Inf fail-closed and multi-row isolation.
    {
        const vocab: usize = 259;
        const hidden: usize = 256;
        const rows: usize = 4;
        const x = try t.allocator.alloc(u16, rows * hidden);
        defer t.allocator.free(x);
        const w = try t.allocator.alloc(u16, vocab * hidden);
        defer t.allocator.free(w);
        @memset(x, 0);
        @memset(w, 0);
        x[0 * hidden] = router.f32ToBf16(1.0);
        x[1 * hidden] = 0x7fc0;
        x[2 * hidden] = 0x7f80;
        x[3 * hidden] = 0xff80;
        w[258 * hidden] = router.f32ToBf16(5.0);
        const ids = try assertLmHeadParity(x, w, rows, vocab, hidden, true, 64);
        defer t.allocator.free(ids);
        try t.expectEqual(@as(u32, 258), ids[0]);
        try t.expectEqual(lm_head.nan_sentinel, ids[1]);
        try t.expectEqual(lm_head.nan_sentinel, ids[2]);
        try t.expectEqual(lm_head.nan_sentinel, ids[3]);
        try lm_head.validateTokens(ids[0..1], vocab);
        for (1..rows) |r| try t.expectError(error.NonFiniteLogit, lm_head.validateTokens(ids[r .. r + 1], vocab));

        // Single non-finite weight (NaN, +Inf, -Inf) in odd vocab tail fails closed on finite input.
        for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }) |poison| {
            w[257 * hidden] = poison;
            const bad_ids = try assertLmHeadParity(x[0..hidden], w, 1, vocab, hidden, true, 64);
            defer t.allocator.free(bad_ids);
            try t.expectEqual(lm_head.nan_sentinel, bad_ids[0]);
            try t.expectError(error.NonFiniteLogit, lm_head.validateTokens(bad_ids, vocab));
        }
    }
}

test "Qwen4 WI-28 S2A lm_head argmax: exhaustive OOM with resize_fail_index=0 fails cleanly" {
    var x: [256]u16 = @splat(0x3f80);
    var w: [131 * 256]u16 = @splat(0x3c00);
    var out: [1]u32 = undefined;
    var idx: usize = 0;
    while (idx < 16) : (idx += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = idx, .resize_fail_index = 0 });
        const res = lm_head.simPipelinedArgmax(failing.allocator(), &x, &w, 1, 131, 256, true, 64, &out);
        if (res) |_| break else |err| try t.expectEqual(error.OutOfMemory, err);
    }
    try t.expect(idx > 0 and idx < 16);
}
