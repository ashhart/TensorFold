//! Benchmark `kv_tier.Tier` latency, miss count, and canonical byte parity across agentic workloads.
const std = @import("std");
const kt = @import("kv_tier.zig");

const page_bytes: usize = 64;

const Result = struct {
    ops: u64,
    misses: u64,
    hits: u64,
    ns: i96,
    digest: u64,
};

const BenchRig = struct {
    gpa: std.mem.Allocator,
    host: []u8,
    dev: []u8,
    tier: kt.Tier,

    fn open(r: *BenchRig, gpa: std.mem.Allocator, pages: usize, frames: usize) !void {
        const host = try gpa.alloc(u8, pages * page_bytes);
        errdefer gpa.free(host);
        for (0..pages) |p| {
            const v: u64 = (@as(u64, p) +% 1) *% 0x9e3779b97f4a7c15;
            std.mem.writeInt(u64, host[p * page_bytes ..][0..8], v, .little);
            @memset(host[p * page_bytes + 8 ..][0 .. page_bytes - 8], @truncate(p ^ 0x5a));
        }
        const dev = try gpa.alloc(u8, frames * page_bytes);
        errdefer gpa.free(dev);
        @memset(dev, 0);
        r.* = .{ .gpa = gpa, .host = host, .dev = dev, .tier = undefined };
        try r.tier.init(gpa, host, frames, page_bytes);
    }

    fn close(r: *BenchRig) void {
        r.tier.deinit();
        r.gpa.free(r.dev);
        r.gpa.free(r.host);
    }

    inline fn access(r: *BenchRig, l: *kt.Lease, id: u32, misses: *u64, hits: *u64, digest: *u64) !void {
        const f = try r.tier.pin(l, id);
        const dst = r.dev[@as(usize, f.frame) * page_bytes ..][0..page_bytes];
        if (f.miss) {
            @memcpy(dst, r.tier.host_page(id));
            misses.* += 1;
        } else {
            hits.* += 1;
        }
        const word = std.mem.readInt(u64, dst[0..8], .little);
        digest.* = (digest.* *% 0x9e3779b97f4a7c15) ^ word;
        try r.tier.unpin(l, id);
    }
};

fn runHotColdScan(io: std.Io, gpa: std.mem.Allocator, frames: usize, hot_n: usize, scan_n: usize, rounds: usize) !Result {
    var r: BenchRig = undefined;
    try r.open(gpa, hot_n + scan_n, frames);
    defer r.close();
    var hot_l: kt.Lease = .{};
    defer r.tier.finish(&hot_l);
    var scan_l: kt.Lease = .{};
    defer r.tier.finish(&scan_l);
    try r.tier.reserve(&hot_l, hot_n, 2);
    try r.tier.cover(&hot_l, hot_n, null);
    try r.tier.reserve(&scan_l, scan_n, 2);
    try r.tier.cover(&scan_l, scan_n, null);

    var ops: u64 = 0;
    var misses: u64 = 0;
    var hits: u64 = 0;
    var digest: u64 = 0x1234_5678_9abc_def0;
    const t0 = std.Io.Clock.awake.now(io);
    for (0..rounds) |round| {
        for (0..2) |_| for (hot_l.pages.ids.items) |id| {
            try r.access(&hot_l, id, &misses, &hits, &digest);
            ops += 1;
        };
        const burst = @min(scan_n, frames * 2);
        const base = (round * burst) % scan_n;
        for (0..burst) |k| {
            const id = scan_l.pages.ids.items[(base + k) % scan_n];
            try r.access(&scan_l, id, &misses, &hits, &digest);
            ops += 1;
        }
    }
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    return .{ .ops = ops, .misses = misses, .hits = hits, .ns = ns, .digest = digest };
}

fn runBimodalPaused(io: std.Io, gpa: std.mem.Allocator, frames: usize, use_cool: bool) !Result {
    const shared_n: usize = 128;
    const active_n: usize = 4;
    const active_priv: usize = 128;
    const paused_n: usize = 8;
    const paused_priv: usize = 128;
    const total = shared_n + active_n * active_priv + paused_n * paused_priv;
    var r: BenchRig = undefined;
    try r.open(gpa, total, frames);
    defer r.close();

    var sys_l: kt.Lease = .{};
    defer r.tier.finish(&sys_l);
    try r.tier.reserve(&sys_l, shared_n, 1);
    try r.tier.cover(&sys_l, shared_n, null);
    var active: [active_n]kt.Lease = @splat(.{});
    defer for (&active) |*l| r.tier.finish(l);
    for (&active) |*l| {
        try r.tier.reserve(l, active_priv, 1);
        try r.tier.cover(l, active_priv, null);
    }
    var paused: [paused_n]kt.Lease = @splat(.{});
    defer for (&paused) |*l| r.tier.finish(l);
    for (&paused) |*l| {
        try r.tier.reserve(l, paused_priv, 1);
        try r.tier.cover(l, paused_priv, null);
    }

    var ops: u64 = 0;
    var misses: u64 = 0;
    var hits: u64 = 0;
    var digest: u64 = 0xfeed_face_cafe_babe;
    const t0 = std.Io.Clock.awake.now(io);
    for (0..16) |round| {
        for (0..2) |_| {
            for (sys_l.pages.ids.items) |id| {
                try r.access(&sys_l, id, &misses, &hits, &digest);
                ops += 1;
            }
            for (&active) |*l| for (l.pages.ids.items) |id| {
                try r.access(l, id, &misses, &hits, &digest);
                ops += 1;
            };
        }
        const p1 = &paused[round % paused_n];
        const p2 = &paused[(round + 1) % paused_n];
        for (p1.pages.ids.items) |id| {
            try r.access(p1, id, &misses, &hits, &digest);
            ops += 1;
        }
        for (p2.pages.ids.items) |id| {
            try r.access(p2, id, &misses, &hits, &digest);
            ops += 1;
        }
        if (use_cool) {
            if (comptime @hasDecl(kt.Tier, "coolLease")) {
                _ = r.tier.coolLease(p1);
                _ = r.tier.coolLease(p2);
            }
        }
    }
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    return .{ .ops = ops, .misses = misses, .hits = hits, .ns = ns, .digest = digest };
}

fn runCohortShift(io: std.Io, gpa: std.mem.Allocator, frames: usize, cohort_n: usize) !Result {
    var r: BenchRig = undefined;
    try r.open(gpa, cohort_n * 2, frames);
    defer r.close();
    var ca: kt.Lease = .{};
    defer r.tier.finish(&ca);
    var cb: kt.Lease = .{};
    defer r.tier.finish(&cb);
    try r.tier.reserve(&ca, cohort_n, 2);
    try r.tier.cover(&ca, cohort_n, null);
    try r.tier.reserve(&cb, cohort_n, 2);
    try r.tier.cover(&cb, cohort_n, null);

    var ops: u64 = 0;
    var misses: u64 = 0;
    var hits: u64 = 0;
    var digest: u64 = 0x0bad_f00d_1122_3344;
    const t0 = std.Io.Clock.awake.now(io);
    for (0..12) |_| for (ca.pages.ids.items) |id| {
        try r.access(&ca, id, &misses, &hits, &digest);
        ops += 1;
    };
    for (0..12) |_| for (cb.pages.ids.items) |id| {
        try r.access(&cb, id, &misses, &hits, &digest);
        ops += 1;
    };
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    return .{ .ops = ops, .misses = misses, .hits = hits, .ns = ns, .digest = digest };
}

fn runZipf(io: std.Io, gpa: std.mem.Allocator, frames: usize, pages: usize, steps: usize) !Result {
    var r: BenchRig = undefined;
    try r.open(gpa, pages, frames);
    defer r.close();
    var l: kt.Lease = .{};
    defer r.tier.finish(&l);
    try r.tier.reserve(&l, pages, 2);
    try r.tier.cover(&l, pages, null);

    var rng = std.Random.DefaultPrng.init(0x2026_1226);
    const rnd = rng.random();
    const log_n = @log(@as(f64, @floatFromInt(pages)));
    var ops: u64 = 0;
    var misses: u64 = 0;
    var hits: u64 = 0;
    var digest: u64 = 0xabcd_ef01_2345_6789;
    const t0 = std.Io.Clock.awake.now(io);
    for (0..steps) |_| {
        const u = rnd.float(f64);
        const idx: usize = @min(pages - 1, @as(usize, @intFromFloat(@exp(u * log_n))) -| 1);
        try r.access(&l, l.pages.ids.items[idx], &misses, &hits, &digest);
        ops += 1;
    }
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    return .{ .ops = ops, .misses = misses, .hits = hits, .ns = ns, .digest = digest };
}

fn runChurn(io: std.Io, gpa: std.mem.Allocator, frames: usize, pages: usize, steps: usize) !Result {
    var r: BenchRig = undefined;
    try r.open(gpa, pages, frames);
    defer r.close();
    var l: kt.Lease = .{};
    defer r.tier.finish(&l);
    try r.tier.reserve(&l, pages, 2);
    try r.tier.cover(&l, pages, null);

    var ops: u64 = 0;
    var misses: u64 = 0;
    var hits: u64 = 0;
    var digest: u64 = 0x55aa_55aa_cc33_cc33;
    const t0 = std.Io.Clock.awake.now(io);
    for (0..steps) |i| {
        try r.access(&l, l.pages.ids.items[i % pages], &misses, &hits, &digest);
        ops += 1;
    }
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    return .{ .ops = ops, .misses = misses, .hits = hits, .ns = ns, .digest = digest };
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const name = if (args.len >= 2) args[1] else "all";
    const cases = [_][]const u8{
        "hot_cold_scan_256",
        "hot_cold_scan_1024",
        "hot_cold_scan_4096",
        "bimodal_tight_768",
        "bimodal_paused_768",
        "bimodal_paused_1024",
        "cohort_shift_1024",
        "zipf_4096",
        "churn_4096",
        "churn_16384",
    };
    for (cases) |c| {
        if (!std.mem.eql(u8, name, "all") and !std.mem.eql(u8, name, c)) continue;
        const res = if (std.mem.eql(u8, c, "hot_cold_scan_256"))
            try runHotColdScan(io, gpa, 256, 160, 1024, 20)
        else if (std.mem.eql(u8, c, "hot_cold_scan_1024"))
            try runHotColdScan(io, gpa, 1024, 640, 4096, 10)
        else if (std.mem.eql(u8, c, "hot_cold_scan_4096"))
            try runHotColdScan(io, gpa, 4096, 2560, 16384, 5)
        else if (std.mem.eql(u8, c, "bimodal_tight_768"))
            try runBimodalPaused(io, gpa, 768, false)
        else if (std.mem.eql(u8, c, "bimodal_paused_768"))
            try runBimodalPaused(io, gpa, 768, true)
        else if (std.mem.eql(u8, c, "bimodal_paused_1024"))
            try runBimodalPaused(io, gpa, 1024, true)
        else if (std.mem.eql(u8, c, "cohort_shift_1024"))
            try runCohortShift(io, gpa, 1024, 640)
        else if (std.mem.eql(u8, c, "zipf_4096"))
            try runZipf(io, gpa, 4096, 16384, 40000)
        else if (std.mem.eql(u8, c, "churn_4096"))
            try runChurn(io, gpa, 4096, 8192, 16384)
        else
            try runChurn(io, gpa, 16384, 24576, 32768);
        std.debug.print("{s} {d} {d} {d} {d} {x:0>16}\n", .{ c, res.ops, res.misses, res.hits, res.ns, res.digest });
    }
}
