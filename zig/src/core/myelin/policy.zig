//! Myelin scratch input buffers, resident weight pools, Hall of Fame DNA transfer, and online commit_every tuner.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../lane_projection.zig");
const fg = @import("genome.zig");
const bench = @import("bench.zig");

pub const max_weights_per_key = 6;
pub const max_weight_pools = 32;
pub const max_scratch_out_bytes: usize = 64 << 20;
pub const commit_candidates = [_]u32{ 4, 8, 16, 32, 0 };
pub const commit_order = [_]usize{ 0, 1, 2, 3, 4, 4, 3, 2, 1, 0 };
pub const commit_samples_per_slot: usize = 3;
pub const commit_warmup_rounds: u32 = 8;

pub const Regime = enum(u8) { decode_m1 = 0, decode_batch = 1, prefill = 2 };

pub const JobOrigin = enum(u8) {
    stage1,
    stage2,
    breed,
    transfer,
    cache,
    forage,
    custom,

    pub fn verb(o: JobOrigin) []const u8 {
        return switch (o) {
            .cache => "Cache hot-swap",
            .transfer => "Cross-layer transfer",
            .breed => "Evolutionary breed",
            .forage => "Deep forage breakthrough",
            .custom => "Live custom hot-inject",
            else => "Hot-swapped",
        };
    }

    pub fn compilePrefix(o: JobOrigin) []const u8 {
        return switch (o) {
            .transfer => "Transferring sibling DNA",
            .breed => "Breeding crossover kernel",
            .cache => "Reloading cached DNA",
            .forage => "Foraging novel multi-gene DNA",
            .custom => "Compiling custom Metal 4",
            else => "Synthesizing Metal 4",
        };
    }
};

pub fn regimeFor(key: fg.ShapeKey, last_rows: u32) Regime {
    if (key.phase == .prefill) return .prefill;
    return if (last_rows <= 1) .decode_m1 else .decode_batch;
}

pub const HallEntry = struct {
    genome: fg.Genome = .{},
    gain_pct: f64 = 0,
    source_id: u32 = 0,
};

/// Cross-pathway memory of winning schedules per workload regime for instant sibling DNA transfer.
pub const HallOfFame = struct {
    entries: [3][6]HallEntry = @splat(@splat(.{})),
    counts: [3]usize = @splat(0),

    pub fn reset(h: *HallOfFame) void {
        h.* = .{};
    }

    pub fn record(h: *HallOfFame, r: Regime, g: fg.Genome, gain_pct: f64, source_id: u32) void {
        const ri = @intFromEnum(r);
        const list = &h.entries[ri];
        const cnt = h.counts[ri];
        for (list[0..cnt]) |*e| {
            if (e.genome.eql(g)) {
                if (gain_pct > e.gain_pct) {
                    e.gain_pct = gain_pct;
                    e.source_id = source_id;
                }
                return;
            }
        }
        if (cnt < list.len) {
            list[cnt] = .{ .genome = g, .gain_pct = gain_pct, .source_id = source_id };
            h.counts[ri] = cnt + 1;
            return;
        }
        var worst: usize = 0;
        for (1..cnt) |i| if (list[i].gain_pct < list[worst].gain_pct) {
            worst = i;
        };
        if (gain_pct > list[worst].gain_pct) {
            list[worst] = .{ .genome = g, .gain_pct = gain_pct, .source_id = source_id };
        }
    }

    pub fn slice(h: *const HallOfFame, r: Regime) []const HallEntry {
        const ri = @intFromEnum(r);
        return h.entries[ri][0..h.counts[ri]];
    }
};

pub const WeightKey = struct { n: u32, k: u32, bits: u8, group: u16 };

pub const WeightPool = struct {
    key: WeightKey = .{ .n = 0, .k = 0, .bits = 0, .group = 0 },
    items: [max_weights_per_key]bench.WeightSet = undefined,
    len: usize = 0,
};

pub const WeightPools = struct {
    pools: [max_weight_pools]WeightPool = @splat(.{}),
    count: usize = 0,

    pub fn register(self: *WeightPools, n: u32, k: u32, bits: u8, group: u16, w: lane.Ref, sb: lane.Ref) void {
        const wkey: WeightKey = .{ .n = n, .k = k, .bits = bits, .group = group };
        for (self.pools[0..self.count]) |*pool| {
            if (!std.meta.eql(pool.key, wkey)) continue;
            for (pool.items[0..pool.len]) |ex| {
                if (std.meta.eql(ex.w.buf, w.buf) and ex.w.off == w.off) return;
            }
            if (pool.len < max_weights_per_key) {
                pool.items[pool.len] = .{ .w = w, .sb = sb };
                pool.len += 1;
            }
            return;
        }
        if (self.count >= max_weight_pools) return;
        var p = &self.pools[self.count];
        p.key = wkey;
        p.items[0] = .{ .w = w, .sb = sb };
        p.len = 1;
        self.count += 1;
    }

    pub fn lookup(self: *const WeightPools, key: fg.ShapeKey) []const bench.WeightSet {
        const wkey: WeightKey = .{ .n = key.n, .k = key.k, .bits = key.bits, .group = key.group };
        for (self.pools[0..self.count]) |*pool| {
            if (std.meta.eql(pool.key, wkey)) return pool.items[0..pool.len];
        }
        return &.{};
    }
};

pub const Scratch = struct {
    x: ?mtl.Buffer = null,
    xs: ?mtl.Buffer = null,
    y_ref: ?mtl.Buffer = null,
    y_cand: ?mtl.Buffer = null,
    filled_k: u32 = 0,
    filled_rows: u32 = 0,

    pub fn deinit(s: *Scratch) void {
        if (s.x) |b| b.deinit();
        if (s.xs) |b| b.deinit();
        if (s.y_ref) |b| b.deinit();
        if (s.y_cand) |b| b.deinit();
        s.* = .{};
    }

    pub fn ensure(s: *Scratch, device: mtl.Device, k: u32, n: u32, elem_bytes: usize, rows: u32) !u32 {
        const stride = ((rows + 15) / 16) * 16;
        const x_bytes = @as(usize, stride) * @as(usize, k) * 2;
        const xs_bytes = @as(usize, k / 64) * @as(usize, stride) * 4;
        const y_bytes = @as(usize, stride) * @as(usize, n) * elem_bytes;
        const shared = mtl.ResourceOptions.shared;
        if (s.x == null or s.x.?.length() < x_bytes) {
            if (s.x) |b| b.deinit();
            s.x = try device.buffer(x_bytes, shared);
            s.filled_k = 0;
        }
        if (s.xs == null or s.xs.?.length() < xs_bytes) {
            if (s.xs) |b| b.deinit();
            s.xs = try device.buffer(xs_bytes, shared);
            s.filled_k = 0;
        }
        if (s.y_ref == null or s.y_ref.?.length() < y_bytes) {
            if (s.y_ref) |b| b.deinit();
            s.y_ref = try device.buffer(y_bytes, shared);
        }
        if (s.y_cand == null or s.y_cand.?.length() < y_bytes) {
            if (s.y_cand) |b| b.deinit();
            s.y_cand = try device.buffer(y_bytes, shared);
        }
        if (s.filled_k != k or s.filled_rows != stride) {
            fillInputs(s.x.?, s.xs.?, k, stride);
            s.filled_k = k;
            s.filled_rows = stride;
        }
        return stride;
    }
};

pub const CommitTuner = struct {
    active_every: u32 = 4,
    warmup_left: u32 = commit_warmup_rounds,
    slot_idx: usize = 0,
    slot_warmed: bool = false,
    slot_count: usize = 0,
    samples: [commit_candidates.len][commit_samples_per_slot * 2]f64 = @splat(@splat(0)),
    counts: [commit_candidates.len]usize = @splat(0),
    medians: [commit_candidates.len]f64 = @splat(0),
    done: bool = false,

    pub fn reset(t: *CommitTuner) void {
        t.* = .{};
    }

    pub fn current(t: *const CommitTuner) u32 {
        if (t.done or t.warmup_left > 0) return t.active_every;
        return commit_candidates[commit_order[t.slot_idx]];
    }

    /// Feeds one decode round's wall time (ns); symmetric mirrored sweep cancels thermal/clock drift.
    pub fn record(t: *CommitTuner, wall_ns: f64, gain_out: *f64) bool {
        if (t.done or wall_ns <= 0) return false;
        if (t.warmup_left > 0) {
            t.warmup_left -= 1;
            return false;
        }
        if (!t.slot_warmed) {
            t.slot_warmed = true;
            return false;
        }
        const ci = commit_order[t.slot_idx];
        const idx = t.counts[ci];
        if (idx < t.samples[ci].len) {
            t.samples[ci][idx] = wall_ns;
            t.counts[ci] = idx + 1;
        }
        t.slot_count += 1;
        if (t.slot_count < commit_samples_per_slot) return false;
        t.slot_idx += 1;
        t.slot_warmed = false;
        t.slot_count = 0;
        if (t.slot_idx < commit_order.len) return false;
        t.done = true;
        for (0..commit_candidates.len) |i| {
            var s = t.samples[i];
            std.mem.sort(f64, &s, {}, std.sort.asc(f64));
            t.medians[i] = 0.5 * (s[2] + s[3]);
        }
        const base = t.medians[0];
        var best_i: usize = 0;
        for (1..commit_candidates.len) |i| {
            if (t.medians[i] > 0 and t.medians[i] < t.medians[best_i]) best_i = i;
        }
        const gain = if (base > 0) (base - t.medians[best_i]) / base * 100.0 else 0;
        if (best_i != 0 and gain >= 1.5) {
            t.active_every = commit_candidates[best_i];
            gain_out.* = gain;
        } else {
            t.active_every = 4;
            gain_out.* = 0;
        }
        return true;
    }
};

pub const RowPlan = struct { test_rows: u32, bench_rows: u32 };

pub fn computeRows(key: fg.ShapeKey, last_rows: u32, max_dispatch_rows: u32) RowPlan {
    const elem_bytes: usize = if (key.output_f32) 4 else 2;
    const row_bytes = @max(@as(usize, key.n) * elem_bytes, 1);
    const max_safe: u32 = @intCast(@max(@as(usize, 1), max_scratch_out_bytes / row_bytes));
    if (key.phase == .decode) {
        const b = @min(@max(last_rows, 1), @min(@as(u32, 16), max_safe));
        const t = @min(@as(u32, 16), max_safe);
        return .{ .test_rows = t, .bench_rows = b };
    }
    const dispatch_cap: u32 = if (max_dispatch_rows >= 16) @min(max_dispatch_rows, 2048) else 128;
    const b = @max(@as(u32, 1), @min(last_rows, @min(dispatch_cap, max_safe)));
    const t = @min(b, @min(@as(u32, 64), max_safe));
    return .{ .test_rows = t, .bench_rows = b };
}

fn fillInputs(x_buf: mtl.Buffer, xs_buf: mtl.Buffer, k: u32, stride: u32) void {
    const x: []u16 = @alignCast(std.mem.bytesAsSlice(u16, x_buf.contents()[0 .. @as(usize, stride) * k * 2]));
    const xs: []f32 = @alignCast(std.mem.bytesAsSlice(f32, xs_buf.contents()[0 .. @as(usize, k / 64) * stride * 4]));
    var seed: u64 = 0x9e3779b97f4a7c15;
    for (0..stride) |r| {
        for (0..k / 64) |g| {
            var acc: f32 = 0;
            for (0..64) |j| {
                seed = seed *% 6364136223846793005 +% 1442695040888963407;
                const unit: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((seed >> 40) & 0xff)) - 128)) * (1.0 / 256.0);
                const bits: u16 = @truncate(@as(u32, @bitCast(unit)) >> 16);
                x[r * k + g * 64 + j] = bits;
                acc += @bitCast(@as(u32, bits) << 16);
            }
            xs[g * stride + r] = acc;
        }
    }
}

pub fn writeJsonString(o: anytype, text: []const u8) !void {
    try o.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try o.writeAll("\\\""),
        '\\' => try o.writeAll("\\\\"),
        '\n' => try o.writeAll("\\n"),
        '\r' => try o.writeAll("\\r"),
        '\t' => try o.writeAll("\\t"),
        else => if (ch < 0x20) try o.print("\\u{x:0>4}", .{ch}) else try o.writeByte(ch),
    };
    try o.writeByte('"');
}

pub fn copyTrunc(dst: anytype, len: *u8, src: []const u8) void {
    const n = @min(src.len, dst.len);
    @memcpy(dst[0..n], src[0..n]);
    len.* = @intCast(n);
}

pub fn estimateBandwidthGbs(chip_name: []const u8) f64 {
    if (std.mem.indexOf(u8, chip_name, "M5 Ultra") != null) return 1024.0;
    if (std.mem.indexOf(u8, chip_name, "M5 Max") != null) return 614.0;
    if (std.mem.indexOf(u8, chip_name, "Ultra") != null) return 800.0;
    if (std.mem.indexOf(u8, chip_name, "M4 Max") != null) return 546.0;
    if (std.mem.indexOf(u8, chip_name, "Max") != null) return 400.0;
    if (std.mem.indexOf(u8, chip_name, "Pro") != null) return 273.0;
    return 150.0;
}

pub fn estimateComputeTflops(chip_name: []const u8) f64 {
    if (std.mem.indexOf(u8, chip_name, "M5 Ultra") != null) return 96.0;
    if (std.mem.indexOf(u8, chip_name, "M5 Max") != null) return 48.0;
    if (std.mem.indexOf(u8, chip_name, "Ultra") != null) return 64.0;
    if (std.mem.indexOf(u8, chip_name, "M4 Max") != null) return 36.0;
    if (std.mem.indexOf(u8, chip_name, "Max") != null) return 28.0;
    if (std.mem.indexOf(u8, chip_name, "Pro") != null) return 16.0;
    return 8.0;
}

pub fn inferRole(k: fg.ShapeKey) []const u8 {
    if (k.n >= 100000) return "lm_head";
    if (k.n >= 3 * k.k and k.n >= 8192) return "mlp_gate_up";
    if (k.k >= 2 * k.n and k.k >= 8192) return "mlp_down";
    if (!k.external_sums and k.k > k.n) return "gdn_out";
    if (!k.external_sums and k.k == k.n) return "attn_out";
    if (k.n == 2 * k.k) return "gdn_qkv";
    if (k.n > 2 * k.k) return "attn_q";
    if (k.n > k.k and k.n < 2 * k.k) return "gdn_zba";
    if (k.n < k.k) return "attn_kv";
    return "linear";
}

test "commit tuner and hall of fame track winners cleanly" {
    var t: CommitTuner = .{};
    var gain: f64 = 0;
    const times = [_]f64{ 40_000_000, 38_000_000, 34_000_000, 35_000_000, 36_000_000 };
    for (0..commit_warmup_rounds) |_| try std.testing.expect(!t.record(40_000_000, &gain));
    var finished = false;
    for (commit_order, 0..) |ci, si| {
        const ns = times[ci];
        try std.testing.expect(!t.record(ns, &gain));
        for (0..commit_samples_per_slot - 1) |_| try std.testing.expect(!t.record(ns, &gain));
        const done = t.record(ns, &gain);
        if (si + 1 == commit_order.len) finished = done else try std.testing.expect(!done);
    }
    try std.testing.expect(finished);
    try std.testing.expectEqual(@as(u32, 16), t.active_every);
    try std.testing.expect(gain > 14.0);

    var hall: HallOfFame = .{};
    hall.record(.decode_m1, .{ .tn = 2, .compact_m1 = true }, 6.4, 3);
    hall.record(.decode_m1, .{ .tn = 2, .compact_m1 = true }, 8.1, 5);
    try std.testing.expectEqual(@as(usize, 1), hall.slice(.decode_m1).len);
    try std.testing.expectEqual(@as(u32, 5), hall.slice(.decode_m1)[0].source_id);
}
