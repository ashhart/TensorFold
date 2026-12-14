//! CUDA stage option validation, layer-range selection, plan building, and rope upload helper for cuda_model.zig.
const std = @import("std");
const env = @import("sys").environment;
const Config = @import("config.zig").Config;
const Pack = @import("pack.zig").Pack;
const plan = @import("plan.zig");
const boot_mem = @import("boot_mem.zig");
const stage = @import("stage_range.zig");

/// TF_DSV41_FRONT_STAGE=1: follower (or front server) opens layers 0..31 without head/DSpark.
pub fn frontStageEnv() !bool {
    return env.read(bool, "TF_DSV41_FRONT_STAGE", false);
}

pub fn isStaged(o: anytype) bool {
    return o.stage_rank != null or o.front_stage;
}

pub fn validateOptions(o: anytype) !void {
    if (o.stage_rank) |which| {
        if (which == .studio or o.front_stage or o.drafts or o.own_prefill or o.layers != null or o.prompt_cache_gib != null or
            o.prefill_rows == 0 or o.prefill_rows > stage.max_window) return error.UnsupportedCudaStage;
    }
    if (o.front_stage) {
        if (o.drafts or o.layers != null or o.prefill_rows == 0 or o.prefill_rows > stage.max_window) return error.UnsupportedCudaStage;
    }
}

pub fn validateTp(o: anytype, rank: u32, world: u32) !void {
    if (o.stage_rank != null and (rank != 0 or world != 1)) return error.UnsupportedCudaStage;
}

pub fn backboneLayers(a: std.mem.Allocator, cfg: *const Config, o: anytype) ![]const u32 {
    if (o.layers) |ls| return a.dupe(u32, ls);
    const range: stage.Range = if (o.stage_rank) |which|
        stage.ranges[@backingInt(which)]
    else if (o.front_stage)
        .{ .first = 0, .end = stage.front_end }
    else
        .{ .first = 0, .end = cfg.layers };
    const all = try a.alloc(u32, range.end - range.first);
    for (all, range.first..) |*l, i| l.* = @intCast(i);
    return all;
}

pub fn buildPlan(gpa: std.mem.Allocator, cfg: *const Config, pack: *const Pack, rank: u32, world: u32, blocks: []const u32, o: anytype, float_linear: bool) !plan.Plan {
    if (o.stage_rank) |which| return plan.buildStage(gpa, cfg, pack, which);
    if (o.front_stage) return plan.buildFrontTp(gpa, cfg, pack, rank, world, float_linear);
    return plan.build(gpa, cfg, pack, .{ .rank = rank, .world = world, .blocks = blocks, .top = true, .dspark = o.drafts, .float_linear = float_linear });
}

pub fn configureForward(f: anytype, backbone: []const u32, o: anytype) void {
    f.layers = backbone;
    f.stage_rank = o.stage_rank;
    f.front_stage = o.front_stage;
    if (o.front_stage) f.graphs_default = true;
}

pub fn validateRuntime(o: anytype, slots: u32, limit: i64, has_kv: bool) !void {
    if (isStaged(o) and (slots != 1 or limit < 1 or limit > stage.max_context))
        return error.UnsupportedCudaStage;
    if ((o.stage_rank == .spark_b or o.front_stage) and !has_kv)
        return error.StageNeedsPagedKv;
}

pub fn uploadRope(gpa: std.mem.Allocator, io: std.Io, a: std.mem.Allocator, assets: []const u8, rope_name: []const u8, want: usize, runner: anytype, f: anytype, driver: anytype) !void {
    const Sink = struct {
        runner: @TypeOf(runner),
        f: @TypeOf(f),
        driver: @TypeOf(driver),
        pub fn table(s: @This(), i: usize, bytes: []const u8) !void {
            const role = ([_][]const u8{ "s.rope.main", "s.rope.comp" })[i];
            const p = s.runner.addressOf(role) orelse return;
            try s.f.upload(p, bytes);
        }
        pub fn done(s: @This()) !void {
            try s.driver.synchronize();
        }
    };
    const sink = Sink{ .runner = runner, .f = f, .driver = driver };
    if (try env.read(bool, "TF_DRAFT_ROPE_EXACT", false)) {
        const cfg = if (@hasField(@TypeOf(f.*), "cfg")) f.cfg else return error.BadRotaryPhase;
        const words = try gpa.alloc(f32, want / 4);
        defer gpa.free(words);
        for (0..2) |kind| {
            const frequencies = exactFrequencies(cfg, kind != 0);
            for (0..words.len / 64) |pos| for (frequencies, 0..) |freq, pair| {
                const value = try @import("rope_freq").phase.at(pos, freq);
                words[pos * 64 + pair] = value.cos;
                words[pos * 64 + 32 + pair] = value.sin;
            };
            try sink.table(kind, std.mem.sliceAsBytes(words));
        }
        try sink.done();
    } else try boot_mem.uploadRope(gpa, io, try std.fs.path.join(a, &.{ assets, rope_name }), want, sink);
}

fn exactFrequencies(c: *const Config, compressed: bool) [32]f32 {
    const dim: f64 = @floatFromInt(c.rope_dim);
    const base: f64 = if (!compressed) c.rope.theta else c.rope.compress_theta;
    const yarn = compressed and c.rope.yarn and c.rope.original_max_positions > 0;
    var f: [32]f32 = undefined;
    for (&f, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatCast(dim));
        v.* = 1.0 / std.math.pow(f32, @floatCast(base), e);
    }
    if (!yarn) return f;
    const orig: f64 = @floatFromInt(c.rope.original_max_positions);
    const corrected = struct {
        fn at(d: f64, o: f64, b: f64, rot: f64) f64 {
            return d * @log(o / (rot * 2 * std.math.pi)) / (2 * @log(b));
        }
    }.at;
    const low = @max(@floor(corrected(dim, orig, base, c.rope.beta_fast)), 0);
    const high = @min(@ceil(corrected(dim, orig, base, c.rope.beta_slow)), dim - 1);
    const factor: f32 = @floatCast(c.rope.factor);
    for (&f, 0..) |*v, i| {
        const ramp: f32 = std.math.clamp((@as(f32, @floatFromInt(i)) - @as(f32, @floatCast(low))) / @as(f32, @floatCast(@max(high - low, 1e-3))), 0, 1);
        const smooth = 1 - ramp;
        v.* = v.* / factor * (1 - smooth) + v.* * smooth;
    }
    return f;
}

test "phase exact: DeepSeek spectra retain YaRN frequencies with FP64 position products" {
    var c: Config = undefined;
    c.rope_dim = 64;
    c.rope = .{};
    for ([_]bool{ false, true }) |compressed| {
        const freq = exactFrequencies(&c, compressed);
        try std.testing.expectEqual(@as(f32, 1), freq[0]);
        for ([_]u64{ 32768, 131071, 221184 }) |pos| for (freq) |f| {
            const got = try @import("rope_freq").phase.at(pos, f);
            const angle = @as(f64, @floatFromInt(pos)) * @as(f64, f);
            try std.testing.expectEqual(@as(f32, @floatCast(@cos(angle))), got.cos);
            try std.testing.expectEqual(@as(f32, @floatCast(@sin(angle))), got.sin);
        };
    }
}
