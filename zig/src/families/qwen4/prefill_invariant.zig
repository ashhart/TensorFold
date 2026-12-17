//! Opt-in chunk-invariant Qwen4 Metal prefill: every kernel is chosen per row, never by a chunk's row count.

// TF_QWEN4_PREFILL_INVARIANT=1 drops row-count-selected kernels so every chunk runs identical per-row math.

const std = @import("std");

pub const env_name = "TF_QWEN4_PREFILL_INVARIANT";

/// Attention pipelines a dispatch takes by the chunk's row count (metal_attention.zig).
const attention_fields = [_][]const u8{ "flash_nax", "sparse_nax", "idx_scores_nax" };
/// DeltaNet pipelines a dispatch takes by the chunk's row count (metal_gdn.zig).
const gdn_fields = [_][]const u8{"chunk_nax"};

/// Pins a loaded Metal GPU's kernels when either prefill invariance switch is 1 (unset and 0 keep defaults).
pub fn apply(gpu: anytype) !void {
    if (try requested()) pin(gpu);
}

/// Either switch that needs the per-row prompt kernels: this one, or the chunk grid built over them.
pub fn requested() !bool {
    const grid = try @import("chunk_grid.zig").enabled();
    return grid or try @import("sys").environment.read(bool, env_name, false);
}

/// Releases the row-count-selected pipelines of a GPU's loaded attention and DeltaNet kernels (either may be absent).
pub fn pin(gpu: anytype) void {
    if (gpu.attention) |*k| inline for (attention_fields) |f| release(k, f);
    if (gpu.gdn) |*k| inline for (gdn_fields) |f| release(k, f);
}

fn release(k: anytype, comptime field: []const u8) void {
    if (@field(k, field)) |*p| p.deinit();
    @field(k, field) = null;
}

/// An Apple GPU's tier from its chip's name ("Apple M5 Max"); `unknown` off Apple silicon.
pub const Tier = enum { base, pro, max, ultra, unknown };

pub fn tierOf(chip: []const u8) Tier {
    if (std.mem.indexOf(u8, chip, "Apple M") == null) return .unknown;
    if (std.mem.indexOf(u8, chip, " Ultra") != null) return .ultra;
    if (std.mem.indexOf(u8, chip, " Max") != null) return .max;
    if (std.mem.indexOf(u8, chip, " Pro") != null) return .pro;
    return .base;
}

/// Widest prompt window per tier (multiple of 128-key tiles, capped at 8192 rows).
pub fn windowCap(t: Tier) usize {
    return switch (t) {
        .base => 2048,
        .pro => 4096,
        .max, .ultra, .unknown => 8192,
    };
}

/// Under the switch, the first of the wide-prefill `candidates` within this chip's tier; 0 (no limit) without it.
pub fn windowStart(a: std.mem.Allocator, io: std.Io, candidates: []const usize) !usize {
    if (!try requested()) return 0;
    const m = @import("sys").machine.detect(a, io);
    return startWithin(candidates, windowCap(tierOf(m.chip())));
}

/// The first of `candidates` (widest first) within `cap`; `candidates.len - 1` (the last) when none is.
pub fn startWithin(candidates: []const usize, cap: usize) usize {
    for (candidates, 0..) |w, i| if (w <= cap) return i;
    return candidates.len - 1;
}

test "Qwen4 prefill invariant: chip tiers by name, off Apple silicon unknown" {
    const t = std.testing;
    try t.expectEqual(Tier.base, tierOf("Apple M5"));
    try t.expectEqual(Tier.pro, tierOf("Apple M5 Pro"));
    try t.expectEqual(Tier.max, tierOf("Apple M5 Max"));
    try t.expectEqual(Tier.ultra, tierOf("Apple M5 Ultra"));
    try t.expectEqual(Tier.max, tierOf("Apple M4 Max"));
    try t.expectEqual(Tier.unknown, tierOf(""));
    try t.expectEqual(Tier.unknown, tierOf("NVIDIA GB10"));
}

test "Qwen4 prefill invariant: tier windows are whole 128-key tiles within the 8192-row step" {
    const t = std.testing;
    for (std.enums.values(Tier)) |tier| {
        const w = windowCap(tier);
        try t.expect(w % 128 == 0 and w <= 8192);
    }
    try t.expect(windowCap(.base) < windowCap(.pro) and windowCap(.pro) < windowCap(.max));
    try t.expectEqual(windowCap(.max), windowCap(.ultra));
}

test "Qwen4 prefill invariant: a tier starts at its widest admitted window, never widening the memory start" {
    const t = std.testing;
    // native_host's wide-prefill candidates; the start is the later of the memory's and the tier's
    const candidates = [_]usize{ 8192, 4096, 2048, 1024, 512, 256, 0 };
    try t.expectEqual(@as(usize, 2), startWithin(&candidates, windowCap(.base)));
    try t.expectEqual(@as(usize, 1), startWithin(&candidates, windowCap(.pro)));
    try t.expectEqual(@as(usize, 0), startWithin(&candidates, windowCap(.max)));
    try t.expectEqual(@as(usize, 0), startWithin(&candidates, windowCap(.ultra)));
    try t.expectEqual(@as(usize, 6), startWithin(&candidates, 128));
    try t.expectEqual(@as(usize, 2), @max(@as(usize, 2), startWithin(&candidates, windowCap(.max))));
}

const FakePipe = struct {
    released: *usize,
    fn deinit(p: *FakePipe) void {
        p.released.* += 1;
    }
};

test "Qwen4 prefill invariant: pin releases exactly the row-count-selected pipelines" {
    const t = std.testing;
    var released: usize = 0;
    const p: FakePipe = .{ .released = &released };
    const Attention = struct { flash_nax: ?FakePipe, sparse_nax: ?FakePipe, idx_scores_nax: ?FakePipe, parts: ?FakePipe };
    const Gdn = struct { chunk_nax: ?FakePipe, fast_step: ?FakePipe };
    var gpu: struct { attention: ?Attention, gdn: ?Gdn } = .{
        .attention = .{ .flash_nax = p, .sparse_nax = p, .idx_scores_nax = null, .parts = p },
        .gdn = .{ .chunk_nax = p, .fast_step = p },
    };
    pin(&gpu);
    try t.expectEqual(@as(usize, 3), released);
    const k = gpu.attention.?;
    try t.expect(k.flash_nax == null and k.sparse_nax == null and k.idx_scores_nax == null and k.parts != null);
    try t.expect(gpu.gdn.?.chunk_nax == null and gpu.gdn.?.fast_step != null);
    // a second pin, and a model without DeltaNet layers, release nothing more
    pin(&gpu);
    var attention_only: struct { attention: ?Attention, gdn: ?Gdn } = .{ .attention = gpu.attention, .gdn = null };
    pin(&attention_only);
    try t.expectEqual(@as(usize, 3), released);
}

test "Qwen4 prefill invariant: TF_QWEN4_PREFILL_INVARIANT is exact 0/1, off when unset, and refuses blank" {
    const t = std.testing;
    const e = @import("sys").environment;
    try t.expect(!e.rule(env_name).blank_default);
    try t.expectEqual(false, try e.value(bool, env_name, null, false));
    try t.expectEqual(false, try e.value(bool, env_name, "0", false));
    try t.expectEqual(true, try e.value(bool, env_name, "1", false));
    for ([_][]const u8{ "", " ", "2", "true", "on", " 1", "1 ", "01" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, env_name, raw, false));
}
