//! Helpers for Muse Glimmer HIP exact parity tests: FP32 logit/argmax tallies, live KV downloads/hashes, and 128K runs.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const family = @import("muse_glimmer");
const c = family.config;
const Engine = family.engine.Engine;

/// Tight PyTorch reference ceilings (intra-HIP path comparisons always use `checkExactBits()`).
pub const max_ref_mean_kl: f64 = 1e-3;
pub const max_ref_kl: f64 = 1e-2;
pub const max_ref_mean_abs: f64 = 0.05;
pub const max_ref_top1_abs: f32 = 0.5;
pub const max_ref_sub_ulp_ties: usize = 1;

/// One BF16 unit-in-the-last-place at finite `x` (2^(exp - 7) for normal numbers).
pub fn bf16Ulp(x: f32) f32 {
    const ax = @abs(x);
    if (!std.math.isFinite(ax)) return 0;
    const exp: u32 = (@as(u32, @bitCast(ax)) >> 23) & 0xff;
    if (exp <= 7) return @bitCast(@as(u32, 0x0001_0000));
    return @bitCast((exp - 7) << 23);
}

pub const rollover_len: usize = c.sliding_window + 320;
pub const context_128k: usize = 131072;
pub const decode_128k_steps: u32 = 64;

/// Exact FP32 argmax matching torch.argmax / tf_mg_argmax_f32: first NaN wins, else largest value with lowest index.
pub fn argmaxF32(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| {
        if (std.math.isNan(row[best])) break;
        if (std.math.isNan(v) or v > row[best]) best = i;
    }
    return @intCast(best);
}

pub const Tally = struct {
    rows: usize = 0,
    elems: usize = 0,
    kl_sum: f64 = 0,
    kl_max: f64 = 0,
    flips: usize = 0,
    sub_ulp_ties: usize = 0,
    gpu_flips: usize = 0,
    nonfinite: usize = 0,
    abs_sum: f64 = 0,
    top1_max_abs: f32 = 0,
    max_abs: f32 = 0,
    bit_diffs: usize = 0,

    pub fn row(t: *Tally, ref: []const f32, got: []const f32, gpu_pick: ?u32, at: usize) void {
        var rm: f32 = -std.math.inf(f32);
        var gm: f32 = -std.math.inf(f32);
        var bad = false;
        for (ref, got) |r, g| {
            if (@as(u32, @bitCast(r)) != @as(u32, @bitCast(g))) t.bit_diffs += 1;
            if (!std.math.isFinite(r) or !std.math.isFinite(g)) {
                bad = true;
                continue;
            }
            const d = @abs(r - g);
            t.abs_sum += @as(f64, d);
            t.max_abs = @max(t.max_abs, d);
            if (r > rm) rm = r;
            if (g > gm) gm = g;
        }
        const rtop = argmaxF32(ref);
        const gtop = argmaxF32(got);
        t.rows += 1;
        t.elems += ref.len;
        if (bad) {
            t.nonfinite += 1;
            return;
        }
        t.top1_max_abs = @max(t.top1_max_abs, @abs(ref[rtop] - got[rtop]));
        var rs: f64 = 0;
        var gs: f64 = 0;
        for (ref, got) |r, g| {
            rs += @exp(@as(f64, r - rm));
            gs += @exp(@as(f64, g - gm));
        }
        const rl = @log(rs);
        const gl = @log(gs);
        var kl: f64 = 0;
        for (ref, got) |r, g| {
            const lp = @as(f64, r - rm) - rl;
            const lq = @as(f64, g - gm) - gl;
            kl += @exp(lp) * (lp - lq);
        }
        t.kl_sum += kl;
        t.kl_max = @max(t.kl_max, kl);
        if (rtop != gtop) {
            const ref_margin = ref[rtop] - ref[gtop];
            const ulp = bf16Ulp(ref[rtop]);
            if (ref_margin < ulp and kl < max_ref_mean_kl) {
                std.debug.print("  row {d} (sub-BF16-ULP tie, margin {e:.3} < ulp {e:.3}): ref top {d} ({d:.6}) over {d}; hip top {d} ({d:.6}) over {d} by {e:.3}; KL {e:.3}\n", .{ at, ref_margin, ulp, rtop, ref[rtop], gtop, gtop, got[gtop], rtop, got[gtop] - got[rtop], kl });
                t.sub_ulp_ties += 1;
            } else {
                std.debug.print("  row {d}: ref top {d} ({d:.6}) over {d} by {e:.3}; hip top {d} ({d:.6}) over {d} by {e:.3}; KL {e:.3}\n", .{ at, rtop, ref[rtop], gtop, ref_margin, gtop, got[gtop], rtop, got[gtop] - got[rtop], kl });
                t.flips += 1;
            }
        }
        if (gpu_pick) |pick| if (pick != gtop) {
            std.debug.print("  row {d}: GPU argmax pick {d} != host FP32 argmax {d} (ref top {d})\n", .{ at, pick, gtop, rtop });
            t.gpu_flips += 1;
        };
    }

    pub fn meanKl(t: Tally) f64 {
        const denom: f64 = @floatFromInt(@max(t.rows, 1));
        return t.kl_sum / denom;
    }

    pub fn meanAbs(t: Tally) f64 {
        const denom: f64 = @floatFromInt(@max(t.elems, 1));
        return t.abs_sum / denom;
    }

    pub fn report(t: Tally, name: []const u8) void {
        std.debug.print("{s}: rows {d} mean KL {e:.3} max KL {e:.3} flips {d} sub_ulp_ties {d} gpu_flips {d} nonfinite {d} mean |diff| {e:.3} top1 |diff| {e:.3} max |diff| {e:.3} bit_diffs {d}\n", .{ name, t.rows, t.meanKl(), t.kl_max, t.flips, t.sub_ulp_ties, t.gpu_flips, t.nonfinite, t.meanAbs(), t.top1_max_abs, t.max_abs, t.bit_diffs });
    }

    pub fn checkRef(t: Tally) !void {
        try std.testing.expect(t.rows > 0);
        try std.testing.expectEqual(@as(usize, 0), t.nonfinite);
        try std.testing.expectEqual(@as(usize, 0), t.flips);
        try std.testing.expect(t.sub_ulp_ties <= max_ref_sub_ulp_ties);
        try std.testing.expectEqual(@as(usize, 0), t.gpu_flips);
        try std.testing.expect(t.meanKl() < max_ref_mean_kl);
        try std.testing.expect(t.kl_max < max_ref_kl);
        try std.testing.expect(t.meanAbs() <= max_ref_mean_abs);
        try std.testing.expect(t.top1_max_abs <= max_ref_top1_abs);
    }

    pub fn checkExactBits(t: Tally) !void {
        try std.testing.expect(t.rows > 0);
        try std.testing.expectEqual(@as(usize, 0), t.nonfinite);
        try std.testing.expectEqual(@as(usize, 0), t.flips);
        try std.testing.expectEqual(@as(usize, 0), t.sub_ulp_ties);
        try std.testing.expectEqual(@as(usize, 0), t.gpu_flips);
        try std.testing.expectEqual(@as(f64, 0.0), t.kl_max);
        try std.testing.expectEqual(@as(f64, 0.0), t.meanAbs());
        try std.testing.expectEqual(@as(f32, 0.0), t.top1_max_abs);
        try std.testing.expectEqual(@as(f32, 0.0), t.max_abs);
        try std.testing.expectEqual(@as(usize, 0), t.bit_diffs);
    }
};

pub fn downloadLogitsAndPicks(e: *Engine, logits: u64, n: usize, got: []f32, picks: []i32) !void {
    try e.stream.synchronize();
    const ldev: hip.DeviceBuffer = .{ .r = e.stream.r, .ptr = @ptrFromInt(logits), .len = n * c.vocab * 4 };
    try ldev.download(0, std.mem.sliceAsBytes(got[0 .. n * c.vocab]));
    const adev: hip.DeviceBuffer = .{ .r = e.stream.r, .ptr = @ptrFromInt(e.drawer.argmaxAt()), .len = n * 4 };
    try adev.download(0, std.mem.sliceAsBytes(picks[0..n]));
}

pub fn compare(a: std.mem.Allocator, e: *Engine, logits: u64, n: usize, ref: []const f32, first: usize, t: *Tally) !void {
    try compareAndKeep(a, e, logits, n, ref, first, t, null);
}

pub fn compareAndKeep(a: std.mem.Allocator, e: *Engine, logits: u64, n: usize, ref: []const f32, first: usize, t: *Tally, keep: ?[]f32) !void {
    const got = try a.alloc(f32, n * c.vocab);
    defer a.free(got);
    const picks = try a.alloc(i32, n);
    defer a.free(picks);
    try downloadLogitsAndPicks(e, logits, n, got, picks);
    if (keep) |dst| @memcpy(dst[0 .. n * c.vocab], got);
    for (0..n) |i| t.row(ref[(first + i) * c.vocab ..][0..c.vocab], got[i * c.vocab ..][0..c.vocab], @intCast(picks[i]), first + i);
}

/// Downloads every live BF16 KV page of `slot` at `at` across all layers and planes in canonical order.
pub fn downloadLiveKvBytes(a: std.mem.Allocator, k: *const family.kv.Kv, slot: usize, at: usize) ![]u8 {
    const total: usize = @intCast(family.snap.bytes(at, 0));
    const out = try a.alloc(u8, total);
    errdefer a.free(out);
    var off: usize = 0;
    for (0..c.layers) |li| {
        const kind = family.kv.kindOf(li);
        const row = k.pages(kind, slot);
        const sp = family.snap.span(kind, at);
        const count: u64 = k.plan.count(kind);
        for (0..family.kv.planes) |plane| {
            const pbase = @as(u64, plane) * count * family.kv.plane_page;
            for (0..sp.n) |i| {
                const q = sp.first + i;
                const pg = row[if (kind == .ring) q % row.len else q];
                try k.pools[li].download(pbase + @as(u64, pg) * family.kv.plane_page, out[off..][0..family.kv.plane_page]);
                off += family.kv.plane_page;
            }
        }
    }
    try std.testing.expectEqual(total, off);
    return out;
}

/// Streams every live BF16 KV page of `slot` at `at` into SHA-256 (bounded host RAM for full 128K checks).
pub fn hashLiveKvBytes(a: std.mem.Allocator, k: *const family.kv.Kv, slot: usize, at: usize) !struct { digest: [32]u8, bytes: u64 } {
    const page_buf = try a.alloc(u8, family.kv.plane_page);
    defer a.free(page_buf);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var total: u64 = 0;
    for (0..c.layers) |li| {
        const kind = family.kv.kindOf(li);
        const row = k.pages(kind, slot);
        const sp = family.snap.span(kind, at);
        const count: u64 = k.plan.count(kind);
        for (0..family.kv.planes) |plane| {
            const pbase = @as(u64, plane) * count * family.kv.plane_page;
            for (0..sp.n) |i| {
                const q = sp.first + i;
                const pg = row[if (kind == .ring) q % row.len else q];
                try k.pools[li].download(pbase + @as(u64, pg) * family.kv.plane_page, page_buf);
                hasher.update(page_buf);
                total += family.kv.plane_page;
            }
        }
    }
    try std.testing.expectEqual(family.snap.bytes(at, 0), total);
    return .{ .digest = hasher.finalResult(), .bytes = total };
}

pub fn buildSequence(a: std.mem.Allocator, len: usize, seed_ids: ?[]const u32) ![]u32 {
    const out = try a.alloc(u32, len);
    if (seed_ids) |src| if (src.len > 0) {
        for (out, 0..) |*dst, i| dst.* = src[i % src.len];
        return out;
    };
    var prng = std.Random.DefaultPrng.init(0x6d67_524f_4c4c);
    const rng = prng.random();
    for (out) |*dst| dst.* = rng.uintLessThan(u32, 100_000) + 16;
    return out;
}

pub fn runGreedy128k(a: std.mem.Allocator, dir: []const u8, drafter_dir: ?[]const u8, prompt: []const u32, max_new: u32) !struct { tokens: []u32, drafted: u64 } {
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    var problem: []const u8 = "";
    var loaded = try family.native.open(a, a, std.testing.io, dev, dir, .{
        .window = context_128k,
        .streams = 1,
        .fixed = true,
        .cache_gib = 0,
        .drafter = drafter_dir,
    }, &problem);
    defer loaded.deinit(loaded.ctx);

    var wall: lanes.backend.WallClock = .{ .io = std.testing.io };
    var s = try lanes.Stream.init(a, .{ .id = if (drafter_dir != null) "128k-draft" else "128k-plain", .prompt = prompt, .max_new = max_new });
    defer s.deinit(a);

    var drafted_wrap: ?lanes.drafted.Drafted = null;
    defer if (drafted_wrap) |*d| d.deinit();

    var facts = loaded.facts;
    const be = if (loaded.drafter) |dr| blk: {
        drafted_wrap = try lanes.drafted.Drafted.init(a, loaded.backend, dr);
        facts = drafted_wrap.?.facts(loaded.facts);
        break :blk drafted_wrap.?.backend();
    } else loaded.backend;

    var cfg = try lanes.Config.init(a, facts, loaded.rows, if (loaded.drafter != null) 16 else 0);
    defer cfg.deinit(a);
    var le = lanes.Engine.init(a, &cfg, be, wall.clock());
    defer le.deinit();
    defer le.release(&s);

    try le.addStream(&s);
    while (le.activeCount() > 0) try le.step();
    return .{ .tokens = try a.dupe(u32, s.emitted()), .drafted = s.drafted };
}
