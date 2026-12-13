//! tf-allotrope-abba: matched ABBA for the Allotrope mixed-precision KV slab —
//! fp16 vs Q8 vs Q4 mid pages on a Qwen3-class cache shape at long context,
//! slab bytes and fill/readout wall times, then bit-exact parity vs Layered.
const std = @import("std");

fn nanos() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}
const at = @import("allotrope");

const NLAYERS = 36;
const ROW = 1024; // 8 kv heads x 128 head_dim
const TOKENS = 16384;
const PARITY_TOKENS = 8192;

fn block(dst: []u16, layer: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed * 7919 + layer * 97 + 3);
    for (dst) |*x| x.* = at.bf16of(prng.random().floatNorm(f32));
}

fn fill(c: *at.Cache, a: std.mem.Allocator, n_tokens: usize) !u64 {
    const buf = try a.alloc(u16, 1024 * ROW);
    defer a.free(buf);
    var t: usize = 0;
    var seed: u64 = 0;
    const t0 = nanos();
    while (t < n_tokens) {
        const n: usize = @min(1024, n_tokens - t);
        for (0..NLAYERS) |layer| {
            seed += 1;
            block(buf[0 .. n * ROW], @intCast(layer), seed);
            try c.update(a, @intCast(layer), buf[0 .. n * ROW], buf[0 .. n * ROW], ROW);
        }
        t += n;
    }
    return @intCast(nanos() - t0);
}

fn fillLayered(l: *at.Layered, a: std.mem.Allocator, n_tokens: usize) !void {
    const buf = try a.alloc(u16, 1024 * ROW);
    defer a.free(buf);
    var t: usize = 0;
    var seed: u64 = 0;
    while (t < n_tokens) {
        const n: usize = @min(1024, n_tokens - t);
        for (0..NLAYERS) |layer| {
            seed += 1;
            block(buf[0 .. n * ROW], @intCast(layer), seed);
            try l.update(a, @intCast(layer), buf[0 .. n * ROW], buf[0 .. n * ROW], ROW);
        }
        t += n;
    }
}

fn readout(c: *at.Cache, a: std.mem.Allocator) !u64 {
    var out: std.ArrayList(u16) = .empty;
    defer out.deinit(a);
    const t0 = nanos();
    for (0..NLAYERS) |layer| {
        try c.denseView(a, @intCast(layer), 'k', &out);
        try c.denseView(a, @intCast(layer), 'v', &out);
    }
    return @intCast(nanos() - t0);
}

const Arm = struct { name: []const u8, kv_bytes: usize, fill_us: u64, readout_us: u64, pages: usize };

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const dense_bytes: usize = NLAYERS * TOKENS * ROW * 2 * 2;
    const cap = dense_bytes + dense_bytes / 4;

    const policies = [_]struct { name: []const u8, pol: at.Policy }{
        .{ .name = "fp16", .pol = .{ .anchor_layers = 0, .mid_bits = 16, .sink_blocks = 0 } },
        .{ .name = "q8", .pol = .{ .anchor_layers = 2, .mid_bits = 8, .sink_blocks = 1 } },
        .{ .name = "q4", .pol = .{ .anchor_layers = 2, .mid_bits = 4, .sink_blocks = 1 } },
    };
    const order = [_]usize{ 0, 1, 2, 2, 1, 0 }; // ABBA

    var arms: [order.len]Arm = undefined;
    for (order, 0..) |pi, i| {
        var c = try at.Cache.init(a, NLAYERS, cap, policies[pi].pol);
        const fill_us = try fill(&c, a, TOKENS);
        const read_us = try readout(&c, a);
        var pages: usize = 0;
        for (0..NLAYERS) |layer| pages += c.vpt.pages(@intCast(layer), 'k').len;
        arms[i] = .{ .name = policies[pi].name, .kv_bytes = c.slab.used, .fill_us = fill_us, .readout_us = read_us, .pages = pages };
        c.deinit(a);
    }

    // Bit-exact parity: every layer's dense view vs the naive reference at the same policy.
    var parity = std.StringHashMap(bool).init(a);
    defer parity.deinit();
    for (policies[1..]) |pa| {
        var c = try at.Cache.init(a, NLAYERS, cap, pa.pol);
        var l = at.Layered.init(a, NLAYERS, pa.pol);
        _ = try fill(&c, a, PARITY_TOKENS);
        try fillLayered(&l, a, PARITY_TOKENS);
        var mismatched = false;
        var cv: std.ArrayList(u16) = .empty;
        var lv: std.ArrayList(u16) = .empty;
        for (0..NLAYERS) |layer| {
            for ([_]u8{ 'k', 'v' }) |w| {
                try c.denseView(a, @intCast(layer), w, &cv);
                try l.denseView(a, @intCast(layer), w, &lv);
                if (!std.mem.eql(u16, cv.items, lv.items)) mismatched = true;
            }
        }
        cv.deinit(a);
        lv.deinit(a);
        try parity.put(pa.name, !mismatched);
        c.deinit(a);
        l.deinit(a);
    }

    std.debug.print("{{\"bench\":\"allotrope_kv_slab_abba\",\"shape\":{{\"layers\":{d},\"row\":{d},\"tokens\":{d},\"dtype\":\"bf16\",\"block\":{d},\"group\":{d}}},\"arms\":[", .{ NLAYERS, ROW, TOKENS, at.block_tokens, at.group });
    for (arms, 0..) |arm, i| {
        std.debug.print("{s}{{\"arm\":\"{s}\",\"kv_bytes\":{d},\"fill_ms\":{d},\"readout_ms\":{d},\"pages\":{d}}}", .{ if (i == 0) "" else ",", arm.name, arm.kv_bytes, arm.fill_us / 1_000_000, arm.readout_us / 1_000_000, arm.pages });
    }
    std.debug.print("],\"parity\":{{\"q8\":{},\"q4\":{}}}}}\n", .{ parity.get("q8").?, parity.get("q4").? });
}
