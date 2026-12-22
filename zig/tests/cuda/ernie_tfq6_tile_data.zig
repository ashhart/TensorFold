//! Synthetic A8 slots for one half of an expert bank, in token order.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const staged = @import("tfq6_a8_staged_tests.zig");
const tfq6 = cuda.tfq6_format;
const moe = cuda.tfq6.moe_rt;
const Rig = @import("contract_rig.zig").Rig;

pub const dims = 2048;
pub const routed = 512;
pub const count = routed / 2;
pub const topk = 10;
pub const reps = 6;
pub const Picks = enum { spread, zipf, boundary };

/// Popularity 1/k over the routed experts, the popular ones at scattered ids.
pub const Zipf = struct {
    cdf: [routed]f64,
    ids: [routed]i32,

    pub fn init(rng: std.Random) Zipf {
        var z: Zipf = undefined;
        var sum: f64 = 0;
        for (&z.cdf, &z.ids, 0..) |*c, *id, k| {
            sum += 1.0 / @as(f64, @floatFromInt(k + 1));
            c.* = sum;
            id.* = @intCast(k);
        }
        rng.shuffle(i32, &z.ids);
        return z;
    }

    fn draw(z: *const Zipf, rng: std.Random) i32 {
        const at = rng.float(f64) * z.cdf[routed - 1];
        for (z.cdf, z.ids) |c, id| if (at < c) return id;
        return z.ids[routed - 1];
    }
};

/// Each row has distinct picks; the remote rank's ids become -1 after sampling.
pub fn picks(out: []i32, how: Picks, zipf: *const Zipf, rng: std.Random) void {
    if (how == .boundary) {
        @memset(out, -1);
        const counts = [_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65 };
        for (counts, 0..) |n, e| {
            for (0..n) |row| out[row * topk + e - 1] = @intCast(e);
        }
        return;
    }
    for (0..out.len / topk) |r| {
        const dst = out[r * topk ..][0..topk];
        for (dst, 0..) |*id, i| {
            while (true) {
                const e: i32 = if (how == .zipf) zipf.draw(rng) else @intCast(rng.uintLessThan(u32, routed));
                if (std.mem.indexOfScalar(i32, dst[0..i], e) != null) continue;
                id.* = e;
                break;
            }
        }
        for (dst) |*id| if (id.* >= count) {
            id.* = -1;
        };
    }
}

pub fn upload(gpu: check.Gpu, rng: std.Random) !cuda.tfq6.OwnedMoeLayer {
    const a = gpu.gpa;
    const bytes = try staged.shard(count, a, rng, .{ .dims = dims, .inter = dims }, 8, true);
    defer a.free(bytes);
    const parsed = try tfq6.validateTfp6Shard(bytes);
    var comp = try moe.compactMoeSlice(a, parsed, count, dims, dims, 0, count);
    defer comp.deinit(a);
    var w = try cuda.DeviceBuffer.fromHost(gpu.d, comp.words);
    errdefer w.free();
    var sc = try cuda.DeviceBuffer.fromHost(gpu.d, comp.scales);
    errdefer sc.free();
    var su = try cuda.DeviceBuffer.fromHost(gpu.d, comp.su_sv);
    errdefer su.free();
    const m = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(comp.metas));
    return .{
        .layer = .{
            .words = w.ptr,
            .scales = sc.ptr,
            .su_sv = su.ptr,
            .metas = m.ptr,
            .dims = dims,
            .inter = dims,
            .experts = count,
            .total_experts = routed,
            .has_gate = comp.has_gate,
            .prefers_a8 = comp.prefers_a8,
        },
        .words = w,
        .scales = sc,
        .su_sv = su,
        .metas = m,
        .bytes = w.len + sc.len + su.len + m.len,
    };
}

pub fn scratch(rig: *Rig, len: usize) !cuda.DeviceBuffer {
    return .{ .d = rig.gpu.d, .ptr = try rig.scratch(len), .len = len, .borrowed = true };
}

pub const Plan = struct {
    ids: u64,
    host: []const i32,
    tiles: [2]usize,

    pub fn make(rig: *Rig, a: std.mem.Allocator, n: usize, how: Picks, zipf: *const Zipf, rng: std.Random) !Plan {
        const sel = try a.alloc(i32, n * topk);
        picks(sel, how, zipf, rng);
        var freq: [count]usize = @splat(0);
        for (sel) |id| if (id >= 0) {
            freq[@intCast(id)] += 1;
        };
        var tiles: [2]usize = @splat(0);
        for (freq) |v| {
            tiles[0] += (v + 15) / 16;
            tiles[1] += (v + 31) / 32;
        }
        return .{ .ids = try rig.input(std.mem.sliceAsBytes(sel)), .host = sel, .tiles = tiles };
    }
};

/// Former A8 loop with independent activation and output widths.
pub fn former(k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: moe.MoeLayer, x: u64, p: Plan, act: u64, ey: u64, raw: bool) !void {
    const rows: u32 = @intCast(p.host.len / topk);
    const mt = try moe.maxTiles(rows, topk, count, 16);
    const tiles = k.moe_batch.?.ptr;
    const slots = tiles + try moe.tilesRegionBytes(k.moe_batch_slots);
    try moe.launchBucketTokens(k, s, p.ids, tiles, slots, rows, topk, topk, count, 16, mt);
    const flags: u32 = if (raw) 14 else 10;
    var a: cuda.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, x, tiles, slots, act }) |v| a.add(v);
    inline for (.{ dims, dims, count, topk, dims, @backingInt(tfq6.MoeActMode.swiglu_softcap) }) |v| a.add(@as(u32, v));
    a.add(@as(f32, 4));
    a.add(@as(f32, 25));
    a.add(flags);
    for (0..4) |_| a.add(@as(u64, 0));
    try cuda.launch.launch(k.moe_gu_a8_batched, .{ .grid = .{ .x = mt, .y = dims / 128 }, .block = .{ .x = 256 } }, s, &a);
    if (raw) return;
    var d: cuda.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, act, tiles, slots, ey }) |v| d.add(v);
    inline for (.{ dims, dims, count, topk, topk, flags }) |v| d.add(@as(u32, v));
    d.add(@as(u64, 0));
    d.add(@as(u64, 0));
    try cuda.launch.launch(k.moe_down_a8_batched, .{ .grid = .{ .x = mt, .y = dims / 128 }, .block = .{ .x = 256 } }, s, &d);
}
