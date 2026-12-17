//! Planner tests: exact sizes for 27B/35B/763B shapes, fail-closed refusals, overflow guards and the schedule.

const std = @import("std");
const forge = @import("plan.zig");
const testing = std.testing;

const max64 = std.math.maxInt(u64);
const max32 = std.math.maxInt(u32);

fn digest(first: u8) forge.Digest {
    var d: forge.Digest = undefined;
    for (&d, 0..) |*b, i| b.* = first +% @as(u8, @intCast(i));
    return d;
}

const shape27: forge.Geometry = .{
    .hidden_dim = 5376,
    .num_layers = 62,
    .vocab_size = 262144,
    .q_dim = 4096,
    .kv_dim = 2048,
    .intermediate_dim = 21504,
    .target_weight_sha256 = digest(1),
    .target_weight_bytes = 14_500_000_000,
};

const shape35: forge.Geometry = .{
    .hidden_dim = 7168,
    .num_layers = 48,
    .vocab_size = 151936,
    .q_dim = 7168,
    .kv_dim = 1024,
    .intermediate_dim = 20480,
    .target_weight_sha256 = digest(1),
    .target_weight_bytes = 19_000_000_000,
};

const shape763: forge.Geometry = .{
    .hidden_dim = 7168,
    .num_layers = 61,
    .vocab_size = 129280,
    .q_dim = 24576,
    .kv_dim = 576,
    .intermediate_dim = 18432,
    .target_weight_sha256 = digest(1),
    .target_weight_bytes = 400_000_000_000,
};

const qvo_down: forge.ModuleMask = .{ .q = true, .v = true, .o = true, .down = true };

fn request(g: forge.Geometry, rank: u16, mask: forge.ModuleMask, depth: u8, vram: u64) forge.Request {
    return .{
        .geometry = g,
        .adapter_rank = rank,
        .target_modules = mask,
        .draft_depth = depth,
        .device_vram_bytes = vram,
        .dtype_bytes = 2,
    };
}

const Expect = struct { params: u64, tensors: u64, artifact: u64, activations: u64, logits: u64, peak: u64 };

/// Values from an independent integer model of the same layout and budget, not from this code.
fn expectPlan(req: forge.Request, want: Expect) !forge.Plan {
    const p = try forge.plan(req, .{});
    try testing.expectEqual(want.params, p.params);
    try testing.expectEqual(want.tensors, p.tensor_count);
    try testing.expectEqual(want.artifact, p.artifact_bytes);
    try testing.expectEqual(want.activations, p.budget.activations);
    try testing.expectEqual(want.logits, p.budget.logits);
    try testing.expectEqual(want.peak, p.budget.peak);
    try testing.expectEqual(want.params * 2, p.budget.adapter);
    try testing.expectEqual(want.params * 16, p.budget.optimizer);
    try testing.expectEqual(req.geometry.target_weight_bytes, p.budget.frozen_weights);
    try testing.expectEqual(@as(u64, 32768), p.steps);
    try testing.expectEqual(@as(u64, 1638), p.warmup_steps);
    return p;
}

fn compact(bytes: u64) bool {
    return bytes >= 250_000_000 and bytes <= 450_000_000;
}

test "27B shape: rank-64 attention adapter sizes, budget and the exact VRAM edge" {
    const want: Expect = .{
        .params = 134_086_656,
        .tensors = 496,
        .artifact = 268_197_408,
        .activations = 6_723_469_312,
        .logits = 805_306_368,
        .peak = 25_516_077_312,
    };
    const p = try expectPlan(request(shape27, 64, .attention, 4, want.peak), want);
    try testing.expect(compact(p.artifact_bytes));
    const short = request(shape27, 64, .attention, 4, want.peak - 1);
    try testing.expectError(error.VramShortfall, forge.plan(short, .{}));
    const b = try forge.budget(request(shape27, 64, .attention, 4, 0), .{});
    try testing.expectEqual(want.peak, b.peak);
}

test "27B shape: rank-32 all-module adapter lands just above the compact band but under the cap" {
    const p = try expectPlan(request(shape27, 32, .all, 4, 32 << 30), .{
        .params = 227_033_088,
        .tensors = 868,
        .artifact = 454_108_192,
        .activations = 7_251_427_328,
        .logits = 805_306_368,
        .peak = 27_717_071_104,
    });
    try testing.expect(!compact(p.artifact_bytes));
    try testing.expectError(error.ArtifactTooLarge, forge.plan(
        request(shape27, 32, .all, 4, 32 << 30),
        .{ .max_artifact_bytes = 454_108_191 },
    ));
}

test "35B shape: rank-32 all-module and rank-64 attention adapters" {
    const a = try expectPlan(request(shape35, 32, .all, 6, 48 << 30), .{
        .params = 196_608_000,
        .tensors = 672,
        .artifact = 393_248_544,
        .activations = 11_430_789_120,
        .logits = 466_747_392,
        .peak = 35_510_222_336,
    });
    try testing.expect(compact(a.artifact_bytes));
    const b = try expectPlan(request(shape35, 64, .attention, 8, 48 << 30), .{
        .params = 138_412_032,
        .tensors = 384,
        .artifact = 276_842_784,
        .activations = 14_101_250_048,
        .logits = 466_747_392,
        .peak = 37_133_155_840,
    });
    try testing.expect(compact(b.artifact_bytes));
    try testing.expectError(error.VramShortfall, forge.plan(request(shape35, 64, .attention, 8, 32 << 30), .{}));
}

test "763B shape: compact adapter, VRAM shortfall on one 80 GiB device, oversized adapter refused" {
    const want: Expect = .{
        .params = 154_161_152,
        .tensors = 488,
        .artifact = 308_345_888,
        .activations = 9_063_890_944,
        .logits = 397_148_160,
        .peak = 413_309_681_664,
    };
    const p = try expectPlan(request(shape763, 32, .attention, 4, 512 << 30), want);
    try testing.expect(compact(p.artifact_bytes));
    try testing.expectError(error.VramShortfall, forge.plan(request(shape763, 32, .attention, 4, 80 << 30), .{}));
    const big = request(shape763, 64, qvo_down, 4, 512 << 30);
    try testing.expectEqual(@as(u64, 378_032_128), try forge.paramCount(big));
    try testing.expectEqual(@as(u64, 756_087_840), try forge.artifactBytes(big));
    try testing.expectError(error.ArtifactTooLarge, forge.plan(big, .{}));
}

test "the artifact refusal wins over a VRAM shortfall, and the cap is inclusive" {
    const req = request(shape27, 64, .attention, 4, 1);
    try testing.expectError(error.ArtifactTooLarge, forge.plan(req, .{ .max_artifact_bytes = 268_197_407 }));
    try testing.expectError(error.VramShortfall, forge.plan(req, .{ .max_artifact_bytes = 268_197_408 }));
}

test "rank, depth, module, dtype, geometry and options are checked before any arithmetic" {
    const ok = request(shape27, 64, .attention, 4, max64);
    _ = try forge.plan(ok, .{});
    for ([_]u16{ 0, 7, 129, std.math.maxInt(u16) }) |r| {
        var q = ok;
        q.adapter_rank = r;
        try testing.expectError(error.RankOutOfRange, forge.plan(q, .{}));
    }
    for ([_]u16{ 8, 128 }) |r| {
        var q = ok;
        q.adapter_rank = r;
        _ = try forge.plan(q, .{ .max_artifact_bytes = max64 });
    }
    for ([_]u8{ 0, 17, 255 }) |d| {
        var q = ok;
        q.draft_depth = d;
        try testing.expectError(error.DraftDepthOutOfRange, forge.plan(q, .{}));
    }
    for ([_]u8{ 1, 16 }) |d| {
        var q = ok;
        q.draft_depth = d;
        _ = try forge.plan(q, .{});
    }
    var none = ok;
    none.target_modules = .{};
    try testing.expectError(error.NoTargetModules, forge.plan(none, .{}));
    for ([_]u8{ 0, 3, 8 }) |d| {
        var q = ok;
        q.dtype_bytes = d;
        try testing.expectError(error.InvalidDtype, forge.plan(q, .{}));
    }
    var unbound = ok;
    unbound.geometry.target_weight_sha256 = @splat(0);
    try testing.expectError(error.UnboundTarget, forge.plan(unbound, .{}));
    inline for (.{ "hidden_dim", "num_layers", "vocab_size", "q_dim", "kv_dim", "intermediate_dim" }) |f| {
        var q = ok;
        @field(q.geometry, f) = 0;
        try testing.expectError(error.InvalidGeometry, forge.plan(q, .{}));
    }
    var weightless = ok;
    weightless.geometry.target_weight_bytes = 0;
    try testing.expectError(error.InvalidGeometry, forge.plan(weightless, .{}));
    const bad = [_]forge.Options{
        .{ .seq_tokens = 0 },         .{ .micro_batch = 0 },        .{ .logit_chunk_tokens = 0 },
        .{ .train_tokens = 0 },       .{ .warmup_permille = 1001 }, .{ .peak_lr_nano = 0 },
        .{ .max_artifact_bytes = 0 },
    };
    for (bad) |o| try testing.expectError(error.InvalidOptions, forge.plan(ok, o));
    _ = try forge.plan(ok, .{ .warmup_permille = 1000 });
}

test "u64 overflow is refused at every stage, with largest-fitting controls" {
    var huge = request(shape27, 128, .all, 16, max64);
    huge.geometry.num_layers = max32;
    huge.geometry.hidden_dim = max32;
    huge.geometry.intermediate_dim = max32;
    try testing.expectError(error.Overflow, forge.paramCount(huge));
    try testing.expectError(error.Overflow, forge.artifactBytes(huge));
    try testing.expectError(error.Overflow, forge.plan(huge, .{}));

    const ok = request(shape27, 64, .attention, 4, max64);
    const b = try forge.budget(ok, .{});
    var edge = ok;
    edge.geometry.target_weight_bytes = max64 - (b.peak - b.frozen_weights);
    try testing.expectEqual(@as(u64, max64), (try forge.plan(edge, .{})).budget.peak);
    edge.geometry.target_weight_bytes += 1;
    try testing.expectError(error.Overflow, forge.plan(edge, .{}));
    try testing.expectError(error.Overflow, forge.plan(ok, .{ .reserve_bytes = max64 }));
    try testing.expectError(error.Overflow, forge.plan(ok, .{ .seq_tokens = max32, .micro_batch = max32 }));
    var wide = ok;
    wide.geometry.vocab_size = max32;
    try testing.expectError(error.Overflow, forge.plan(wide, .{ .logit_chunk_tokens = max32 }));
    _ = try forge.plan(wide, .{ .logit_chunk_tokens = 1 });
    const long = try forge.plan(ok, .{ .train_tokens = max64, .warmup_permille = 1000 });
    try testing.expectEqual(@as(u64, max64 / 2048 + 1), long.steps);
    try testing.expectEqual(long.steps, long.warmup_steps);
    _ = try long.stepAt(long.steps - 1);
}

test "module mask counts and the per-module dims follow the geometry" {
    try testing.expectEqual(@as(u32, 4), forge.ModuleMask.attention.count());
    try testing.expectEqual(@as(u32, 7), forge.ModuleMask.all.count());
    try testing.expectEqual(@as(u32, 4), qvo_down.count());
    try testing.expect(qvo_down.has(.down) and !qvo_down.has(.k) and !qvo_down.has(.gate));
    try testing.expectEqual([2]u64{ 4096, 5376 }, shape27.dims(.o));
    try testing.expectEqual([2]u64{ 5376, 2048 }, shape27.dims(.v));
    try testing.expectEqual([2]u64{ 21504, 5376 }, shape27.dims(.down));
    var one = request(shape27, 8, .{ .k = true }, 1, max64);
    one.geometry.num_layers = 1;
    try testing.expectEqual(@as(u64, 8 * (5376 + 2048)), try forge.paramCount(one));
    try testing.expectEqual(@as(u64, 256 + 8 * 5376 * 2 + 8 * 2048 * 2 + 32), try forge.artifactBytes(one));
    var odd = one;
    odd.geometry.hidden_dim = 100;
    odd.geometry.kv_dim = 36;
    odd.dtype_bytes = 1;
    try testing.expectEqual(@as(u64, 256 + 1024 + 512 + 32), try forge.artifactBytes(odd));
}

test "schedule: deterministic seeds bound to the whole plan, depth curriculum, warmup and decay" {
    const p = try forge.plan(request(shape27, 64, .attention, 4, max64), .{});
    const s0 = try p.stepAt(0);
    try testing.expectEqual(@as(u64, 137406521382471796), s0.seed);
    try testing.expectEqual(@as(u64, 16434918192595679689), (try p.stepAt(1)).seed);
    try testing.expectEqual(s0, try p.stepAt(0));
    try testing.expectEqual(@as(u8, 1), s0.depth);
    try testing.expectEqual(@as(u32, 1000), s0.temperature_milli);
    try testing.expectEqual(@as(u32, 122), s0.lr_nano);
    try testing.expectEqual(@as(u32, 200_000), (try p.stepAt(p.warmup_steps - 1)).lr_nano);
    try testing.expectEqual(@as(u32, 200_000), (try p.stepAt(p.warmup_steps)).lr_nano);
    try testing.expectEqual(@as(u32, 20_006), (try p.stepAt(p.steps - 1)).lr_nano);
    try testing.expectEqual(@as(u64, 16384), p.ramp_steps);
    try testing.expectEqual(@as(u8, 2), (try p.stepAt(8192)).depth);
    try testing.expectEqual(@as(u8, 3), (try p.stepAt(10923)).depth);
    try testing.expectEqual(@as(u8, 4), (try p.stepAt(p.ramp_steps)).depth);
    try testing.expectEqual(@as(u8, 3), (try p.stepAt(p.ramp_steps - 1)).depth);
    var prev = s0;
    var i: u64 = 1;
    while (i < p.steps) : (i += 97) {
        const s = try p.stepAt(i);
        try testing.expect(s.depth >= prev.depth and s.depth <= 4 and s.seed != prev.seed);
        prev = s;
    }
    try testing.expectError(error.StepOutOfRange, p.stepAt(p.steps));
    var other = request(shape27, 64, .attention, 4, max64);
    other.geometry.target_weight_sha256 = digest(2);
    try testing.expect((try (try forge.plan(other, .{})).stepAt(0)).seed != s0.seed);
    const k_only = try forge.plan(request(shape27, 64, .{ .q = true, .v = true, .o = true }, 4, max64), .{});
    try testing.expect((try k_only.stepAt(0)).seed != s0.seed);
    try testing.expect((try (try forge.plan(p.request, .{ .peak_lr_nano = 1 })).stepAt(0)).seed != s0.seed);
    try testing.expectEqual(forge.stepSeed(p.digest, 7), (try p.stepAt(7)).seed);
}

test "schedule: a one-step plan and depth one never ramp" {
    const p = try forge.plan(request(shape27, 8, .attention, 1, max64), .{ .train_tokens = 1 });
    try testing.expectEqual(@as(u64, 1), p.steps);
    try testing.expectEqual(@as(u64, 1), p.warmup_steps);
    const s = try p.stepAt(0);
    try testing.expectEqual(@as(u8, 1), s.depth);
    try testing.expectEqual(@as(u32, 200_000), s.lr_nano);
}

fn scheduleWindow(gpa: std.mem.Allocator, p: *const forge.Plan) !void {
    const steps = try forge.scheduleAlloc(gpa, p, 5, 64);
    defer gpa.free(steps);
    for (steps, 5..) |s, i| try testing.expectEqual(try p.stepAt(i), s);
}

test "schedule window allocates exactly and leaks nothing on failure" {
    const p = try forge.plan(request(shape35, 32, .all, 6, max64), .{});
    try testing.checkAllAllocationFailures(testing.allocator, scheduleWindow, .{&p});
    try testing.expectError(error.StepOutOfRange, forge.scheduleAlloc(testing.allocator, &p, p.steps - 2, 3));
    const tail = try forge.scheduleAlloc(testing.allocator, &p, p.steps - 2, 2);
    defer testing.allocator.free(tail);
    try testing.expectEqual(p.steps - 1, tail[1].index);
}
