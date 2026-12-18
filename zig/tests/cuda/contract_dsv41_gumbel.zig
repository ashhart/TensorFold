//! Split proposals: reference choices, exceptional refusal, repeats, guards and planted wrong ids.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
extern "c" fn log(f64) f64;
const chunk = 2048;
const Image = struct {
    pub const bytes align(16) = @embedFile("contract_fatbin_dsv41_sampling").*;
};
const served = [_]c.Shape{
    .{ .rows = 1, .n = 129280, .k = 0 }, .{ .rows = 16, .n = 64640, .k = 0 },
    .{ .rows = 3, .n = 43008, .k = 0 },  .{ .rows = 3, .n = 43264, .k = 0 },
    .{ .rows = 2, .n = 2049, .k = 0 },
};
fn noSums(_: c.Shape) usize {
    return 0;
}
fn key(v: f32, token_id: u32) u64 {
    const bits: u32 = @bitCast(v + 0.0);
    return @as(u64, if (bits & 0x8000_0000 == 0) bits | 0x8000_0000 else ~bits) << 32 | (0xFFFF_FFFF - token_id);
}
fn id(k: u64) u32 {
    return 0xFFFF_FFFF - @as(u32, @truncate(k));
}

const Fixture = struct {
    rig: Rig,
    chunk_fn: cuda.Function,
    fin_fn: cuda.Function,
    final: bool,
    fault: bool,
    shape: c.Shape = undefined,
    values: []f32 = &.{},
    seed: u64 = 0,
    dev: u64 = 0,
    metadata: u64 = 0,
    scores: u64 = 0,
    keys: u64 = 0,
    out: u64 = 0,
    chunks: usize = 0,
    const vt = g.hooks(Fixture);

    fn kernel(f: *Fixture) g.Kernel {
        return .{ .spec = .{
            .name = if (f.fault) (if (f.final) "control: dsv41 gumbel fin wrong ids" else "control: dsv41 gumbel chunk wrong ids") else (if (f.final) "cuda dsv41 gumbel fin proposals" else "cuda dsv41 gumbel chunk proposals"),
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{ .stated = "nonfinite input or score refuses with key zero; finite winners match host log and original-logit tie order" },
            .tiles = .{ .{ .size = 16 }, .{ .size = chunk }, .{} },
            .served = &served,
        }, .ctx = f, .vt = &vt, .control = if (f.fault) .shapes else null };
    }
    fn deinit(f: *Fixture) void {
        f.rig.gpu.gpa.free(f.values);
        f.values = &.{};
        f.rig.deinit();
    }
    pub fn prepare(f: *Fixture, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        f.rig.reset();
        f.rig.gpu.gpa.free(f.values);
        f.values = &.{};
        if (shape.n == 0 or shape.n > 129280 or shape.rows == 0 or shape.rows > 65535) return false;
        f.shape = shape;
        f.seed = seed;
        const a = f.rig.gpu.gpa;
        f.values = try a.alloc(f32, shape.rows * shape.n);
        var random = std.Random.DefaultPrng.init(seed);
        for (f.values) |*v| v.* = random.random().float(f32) * 8 - 4;
        const meta = try a.alloc(u64, 1 + shape.rows);
        defer a.free(meta);
        meta[0] = seed;
        for (0..shape.rows) |r| {
            meta[r + 1] = std.math.maxInt(u64) -% (r * 719);
            const row = f.values[r * shape.n ..][0..shape.n];
            row[shape.n - 1] = 64;
            if (fill == .nonfinite) row[shape.n / 2] = switch (r % 3) {
                0 => std.math.nan(f32),
                1 => std.math.inf(f32),
                else => -std.math.inf(f32),
            };
        }
        f.dev = try f.rig.input(std.mem.sliceAsBytes(f.values));
        f.metadata = try f.rig.input(std.mem.sliceAsBytes(meta));
        f.chunks = std.math.divCeil(usize, shape.n, chunk) catch unreachable;
        const bytes = 8 * shape.rows * f.chunks;
        f.scores = if (f.final) try f.rig.scratch(bytes) else try f.rig.output(bytes);
        f.keys = if (f.final) try f.rig.scratch(bytes) else try f.rig.output(bytes);
        if (f.final) f.out = try f.rig.output(16 * shape.rows);
        return true;
    }
    pub fn run(f: *Fixture) !void {
        var args: cuda.Args = .{};
        args.add(f.dev);
        args.add(@as(i64, @intCast(f.shape.n)));
        args.add(@as(c_int, @intCast(f.shape.n)));
        args.add(@as(c_int, chunk));
        args.add(@as(c_int, @intFromBool(f.fault)));
        args.add(f.metadata);
        args.add(@as(f64, 1));
        args.add(f.scores);
        args.add(f.keys);
        try cuda.launch.launch(f.chunk_fn, .{
            .grid = .{ .x = @intCast(f.chunks), .y = @intCast(f.shape.rows) },
            .block = .{ .x = 256 },
        }, f.rig.s, &args);
        if (f.final) {
            var fin: cuda.Args = .{};
            fin.add(f.scores);
            fin.add(f.keys);
            fin.add(@as(c_int, @intCast(f.chunks)));
            fin.add(f.out);
            try cuda.launch.launch(f.fin_fn, .{ .grid = .{ .x = @intCast(f.shape.rows) }, .block = .{ .x = 32 } }, f.rig.s, &fin);
        }
        try f.rig.s.synchronize();
    }
    pub fn count(f: *Fixture) usize {
        return if (f.final) 16 * f.shape.rows else 16 * f.shape.rows * f.chunks;
    }
    pub fn reference(_: *Fixture, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(f: *Fixture, _: g.Gate) !?[]const u8 {
        const raw = try f.rig.outputBytes();
        const n = if (f.final) f.shape.rows else f.shape.rows * f.chunks;
        for (0..n) |j| {
            const r = if (f.final) j else j / f.chunks;
            const lo = if (f.final) 0 else (j % f.chunks) * chunk;
            const hi = if (f.final) f.shape.n else @min(f.shape.n, lo + chunk);
            var winner: u64 = 0;
            var score = -std.math.inf(f64);
            var valid = true;
            const pos = std.math.maxInt(u64) -% (r * 719);
            for (lo..hi) |col| {
                const v = f.values[r * f.shape.n + col];
                const next = @as(f64, v) - log(-log(lanes.sampling.uniform(f.seed, pos, col)));
                valid = valid and std.math.isFinite(v) and std.math.isFinite(next);
                const order = key(v, @intCast(col));
                if (!std.math.isNan(next) and (winner == 0 or next > score or (next == score and order > winner))) {
                    winner = order;
                    score = next;
                }
            }
            const at = if (f.final) 16 * j + 8 else 8 * n + 8 * j;
            const got = std.mem.readInt(u64, raw[at..][0..8], .little);
            if (!valid) {
                if (got != 0) return "exceptional row did not request host resolution";
            } else if (got == 0 or id(got) != id(winner) or got != winner) return "device proposal differs from host reference";
        }
        return null;
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    module: cuda.Module,
    fixtures: [4]Fixture,
    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try a.create(Set);
        errdefer a.destroy(set);
        var module = try cuda.Module.load(gpu.d, &Image.bytes);
        errdefer module.unload();
        const chunk_fn = try module.function("dsv41_sampling_gumbel_chunk_v2");
        const fin_fn = try module.function("dsv41_sampling_gumbel_fin_v2");
        set.* = .{ .gpa = a, .module = module, .fixtures = undefined };
        for (&set.fixtures, 0..) |*f, i| f.* = .{ .rig = .{ .gpu = gpu, .s = s }, .chunk_fn = chunk_fn, .fin_fn = fin_fn, .final = i >= 2, .fault = i % 2 == 1 };
        for (&set.fixtures) |*f| try list.append(a, f.kernel());
        return set;
    }
    pub fn deinit(set: *Set) void {
        for (&set.fixtures) |*f| f.deinit();
        set.module.unload();
        set.gpa.destroy(set);
    }
};

test "dsv41 sampling contract: both launches, controls and served tails are registered" {
    std.testing.refAllDecls(Fixture);
    std.testing.refAllDecls(Set);
    for (0..4) |i| {
        var fixture: Fixture = .{ .rig = undefined, .chunk_fn = undefined, .fin_fn = undefined, .final = i >= 2, .fault = i % 2 == 1 };
        const k = fixture.kernel();
        try std.testing.expectEqual(i % 2 == 1, k.control != null);
        try std.testing.expectEqual(@as(usize, served.len), k.spec.served.len);
        try std.testing.expectEqual(@as(usize, 129280), k.spec.served[0].n);
        try std.testing.expectEqual(@as(usize, 2049), k.spec.served[served.len - 1].n);
    }
}
