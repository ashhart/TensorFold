//! Kept prompt states take half the room below the memory cap, with a 16 GiB floor when room permits.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const mtl = @import("metal");
const math = @import("cache_budget.zig");

pub const GiB = mtl.ResidencySet.GiB;
/// The share of RAM a served model may hold: the rest stays with macOS and other processes.
pub const SHARE_PERCENT = mtl.ResidencySet.share_percent;
/// Kept back from the cache for buffers that grow with long prompts.
pub const MARGIN: u64 = mtl.ResidencySet.margin;
/// The automatic budget's floor when room permits; an explicit --prompt-cache-gib takes precedence.
pub const DEFAULT_MINIMUM: u64 = 16 * GiB;

/// The cache's budget, what fits under the cap, and the cap itself (bytes).
pub const Fit = math.Fit;

/// Use `gib` when given; otherwise half the room, with the automatic floor.
pub fn fit(total: u64, ready: u64, gib: ?f64, over: bool) error{CacheOverCap}!Fit {
    return fitUnder(total / 100 * SHARE_PERCENT, ready, gib, over);
}

/// `fit` under a given ceiling `cap` (bytes) instead of 70% of RAM: a load limit covers the cache as well.
pub fn fitUnder(cap: u64, ready: u64, gib: ?f64, over: bool) error{CacheOverCap}!Fit {
    return math.fitUnder(cap, ready, gib, over, .{ .margin = MARGIN, .ceiling = defaultBudget(cap -| ready -| MARGIN) });
}

/// Half the room, at least 16 GiB when available, and never beyond the room.
pub fn defaultBudget(room: u64) u64 {
    return @min(room, @max(DEFAULT_MINIMUM, room / 2));
}

/// Automatic --parallel leaves MARGIN and cache room past one stream, so default/asked caching is not starved.
pub fn automaticStreamRoom(left: u64, unit: u64, fixed: u64, o: api.Open) u64 {
    if (o.lanes_fixed or o.lanes <= 1) return left;
    const after = left -| fixed;
    if (o.prompt_cache_gib) |g| {
        if (g <= 0) return left;
        const need = std.math.lossyCast(u64, g * @as(f64, @floatFromInt(GiB))) +| MARGIN;
        return @max(@min(left, unit), after -| need);
    }
    const avail = after -| unit -| MARGIN;
    const reserve = MARGIN + @min(DEFAULT_MINIMUM, avail / 2);
    return @max(@min(left, unit), after -| reserve);
}

/// Whether `bytes` held at once and the margin stay inside the 70% share of `total` bytes of RAM (0: unknown, never).
pub fn fitsLoadLimit(bytes: u64, total: u64) bool {
    return residentFits(0, bytes, total);
}

/// Whether a residency set holding `held` bytes may take `added` more inside the 70% limit (RAM null: never).
pub const residentFits = mtl.ResidencySet.fits;

/// The load ceiling: 70% of RAM, or a positive GB limit capped by RAM and the GPU working set.
pub const Ceiling = struct { bytes: u64, default: u64, asked: bool = false, capped: bool = false };

pub fn ceiling(total: u64, most: u64, text: ?[]const u8) error{BadLoadLimit}!Ceiling {
    const default = total / 100 * SHARE_PERCENT;
    const t = std.mem.trim(u8, text orelse "", " \t");
    if (t.len == 0) return .{ .bytes = @min(total, @min(most, default)), .default = default };
    const gb = std.fmt.parseFloat(f64, t) catch return error.BadLoadLimit;
    if (!std.math.isFinite(gb) or gb <= 0) return error.BadLoadLimit;
    const top: f64 = @floatFromInt(@min(total, most));
    return .{ .bytes = @intFromFloat(@min(gb * 1e9, top)), .default = default, .asked = true, .capped = gb * 1e9 > top };
}

/// This machine's RAM (null where the OS does not say).
pub const ram = mtl.ResidencySet.totalRam;

/// The shared process-footprint reader used by load accounting and prompt-cache sizing.
pub fn footprint() ?u64 {
    if (comptime builtin.os.tag == .linux and !builtin.is_test) {
        if (mtl.Device.init()) |dev| {
            defer dev.deinit();
            return dev.allocated();
        } else |_| {}
    }
    return @import("sys").memory_policy.footprint();
}

/// The Mac hosts' session peak: the footprint's high-water mark since the last `reset_peak`.
var host_peak: std.atomic.Value(u64) = .init(0);

/// The mark after a reading: a reset restarts it at the footprint now, else it climbs to the reading's most.
fn peakAfter(mark: *std.atomic.Value(u64), reading: u64, reset_peak: bool) u64 {
    if (reset_peak) mark.store(reading, .monotonic) else _ = mark.fetchMax(reading, .monotonic);
    return mark.load(.monotonic);
}

/// A Mac host's memory counts from the process footprint; a zero limit means the family has none configured.
pub fn hostMemory(limit_bytes: u64, reset_peak: bool) ?api.Memory {
    const active = footprint() orelse return null;
    const peak = peakAfter(&host_peak, active, reset_peak);
    return .{
        .active = active,
        .cache = 0,
        .peak = peak,
        .pinned = 0,
        .limit = if (limit_bytes > 0) limit_bytes else null,
    };
}

/// An explicit or automatic budget; without a memory reading, cap the working-set estimate conservatively.
pub fn budget(gib: ?f64, over: bool, spare: u64, a: std.mem.Allocator, why: *[]const u8, rank: []const u8) !api.PromptCachePlan {
    return budgetBeside(gib, over, spare, 0, a, why, rank);
}

/// budget, with `later` bytes the server takes after load (streams' caches on first use) counted as in use.
pub fn budgetBeside(gib: ?f64, over: bool, spare: u64, later: u64, a: std.mem.Allocator, why: *[]const u8, rank: []const u8) !api.PromptCachePlan {
    return budgetUnderBeside(null, gib, over, spare, later, a, why, rank, null);
}

/// `budget` under a load limit, with the sessions already counted in the footprint.
pub fn budgetUnder(limit: ?u64, gib: ?f64, over: bool, spare: u64, a: std.mem.Allocator, why: *[]const u8, rank: []const u8) !api.PromptCachePlan {
    return budgetUnderBeside(limit, gib, over, spare, 0, a, why, rank, null);
}

/// A family's allocated buffers can further bound the automatic grant before its receipt is printed.
pub fn budgetUnderMaximum(limit: ?u64, gib: ?f64, over: bool, spare: u64, maximum: u64, a: std.mem.Allocator, why: *[]const u8, rank: []const u8) !api.PromptCachePlan {
    return budgetUnderBeside(limit, gib, over, spare, 0, a, why, rank, maximum);
}

/// A host that sizes sessions after the cache retains its fixed automatic ceiling.
pub fn budgetUnderFixed(limit: ?u64, gib: ?f64, over: bool, spare: u64, a: std.mem.Allocator, why: *[]const u8, rank: []const u8) !api.PromptCachePlan {
    return budgetUnderBeside(limit, gib, over, spare, 0, a, why, rank, DEFAULT_MINIMUM);
}

/// Fit under the load ceiling, with either a fixed family default or half the room after the margin.
pub fn fitUnderDefault(cap: u64, ready: u64, gib: ?f64, over: bool, fixed: ?u64) error{CacheOverCap}!Fit {
    return math.fitUnder(cap, ready, gib, over, .{ .margin = MARGIN, .ceiling = fixed orelse defaultBudget(cap -| ready -| MARGIN) });
}

/// Plan under one ceiling, counting stream memory that is allocated after load.
fn budgetUnderBeside(limit: ?u64, gib: ?f64, over: bool, spare: u64, later: u64, a: std.mem.Allocator, why: *[]const u8, rank: []const u8, fixed: ?u64) !api.PromptCachePlan {
    const total = ram() orelse 0;
    const loaded = footprint() orelse 0;
    if (total == 0 or loaded == 0) {
        const proposed = if (gib) |g| (if (g > 0) std.math.lossyCast(u64, g * GiB) else 0) else @min(spare, DEFAULT_MINIMUM);
        const b = if (gib == null and fixed != null) @min(proposed, fixed.?) else proposed;
        std.log.info("prompt cache: {d:.1} GiB for kept prompt states{s} (no memory reading)", .{ gibs(b), rank });
        return .{ .source = if (gib != null) .explicit else .metal_working_set, .budget_bytes = b, .explicit_budget = gib != null };
    }
    const ready = loaded + later;
    const streams = if (later > 0) try std.fmt.allocPrint(a, " and {d:.1} GiB reserved outside that reading", .{gibs(later)}) else "";
    const cap = limit orelse total / 100 * SHARE_PERCENT;
    const f = fitUnderDefault(cap, ready, gib, over, fixed) catch |e| {
        const left = (fitUnder(cap, ready, null, false) catch unreachable).room; // without a given budget it never refuses
        if (limit != null) {
            why.* = try std.fmt.allocPrint(a, "--prompt-cache-gib {d} would take this server past its load limit: it holds {d:.1} GiB once loaded{s}, the limit is {d:.1} GiB, and {d} GiB stays free for prompt buffers, so {d:.1} GiB is left for kept prompt states. Pass a smaller one, raise the limit, leave --prompt-cache-gib out for the default {d:.1} GiB, or add --prompt-cache-over-cap to keep {d} GiB anyway.", .{ gib.?, gibs(loaded), streams, gibs(cap), MARGIN >> 30, gibs(left), gibs(@min(left, fixed orelse defaultBudget(left))), gib.? });
        } else why.* = try std.fmt.allocPrint(a, "--prompt-cache-gib {d} would take this server past 70% of this Mac's memory: it holds {d:.1} GiB once loaded{s}, 70% of {d:.0} GiB is {d:.1} GiB, and {d} GiB stays free for prompt buffers, so {d:.1} GiB is left for kept prompt states. Pass a smaller one{s}, leave --prompt-cache-gib out for the default {d:.1} GiB, or add --prompt-cache-over-cap to keep {d} GiB anyway.", .{ gib.?, gibs(loaded), streams, gibs(total), gibs(total / 100 * SHARE_PERCENT), MARGIN >> 30, gibs(left), if (later > 0) ", serve a smaller --parallel" else "", gibs(@min(left, fixed orelse defaultBudget(left))), gib.? });
        return e;
    };
    const default_note = if (gib != null) "" else if (fixed != null) (if (fixed.? == DEFAULT_MINIMUM) "; default: at most 16 GiB before session sizing; --prompt-cache-gib overrides it" else "; default: bounded by the remaining allowance; --prompt-cache-gib overrides it") else "; default: half the room, at least 16 GiB when available; --prompt-cache-gib overrides it";
    std.log.info("prompt cache: {d:.1} GiB from {d:.1} GiB free under the {s} ({d:.1} GiB in use once loaded{s}, {d:.0} GiB of RAM, {d} GiB kept for prompt buffers){s}{s}{s}", .{ gibs(f.budget), gibs(f.room), if (limit != null) "load limit" else "70% cap", gibs(loaded), streams, gibs(total), MARGIN >> 30, if (f.budget > f.room) ", past the cap by --prompt-cache-over-cap" else "", rank, default_note });
    return .{
        .source = .physical_footprint,
        .budget_bytes = f.budget,
        .explicit_budget = gib != null,
        .over_cap = f.budget > f.room,
        .ram_bytes = total,
        .ready_footprint_bytes = loaded,
        .cap_bytes = f.cap,
        .room_bytes = f.room,
        .margin_bytes = MARGIN,
    };
}

/// GiB with one decimal, for log lines and messages.
pub const gibs = mtl.ResidencySet.gibs;

test "the default budget is what 70% of RAM leaves past the footprint at ready and the margin" {
    const ram256: u64 = 256 * GiB;
    const f = try fit(ram256, 172 * GiB, null, false); // this tip on a 256 GB M5 Ultra
    try std.testing.expectEqual(ram256 / 100 * 70, f.cap);
    try std.testing.expectEqual(f.cap - 174 * GiB, f.budget);
    try std.testing.expect(gibs(f.budget) > 5.0 and gibs(f.budget) < 5.3);
    try std.testing.expectEqual(@as(u64, 0), (try fit(ram256, 179 * GiB, null, false)).budget); // nothing left: no cache
    try std.testing.expectEqual(@as(u64, 0), (try fit(192 * GiB, 172 * GiB, null, false)).budget); // a 192 GB Mac: past the cap already
}

test "the default takes half the room above 16 GiB, an explicit budget wins, and zero turns the cache off" {
    const ram128: u64 = 128 * GiB;
    const ready: u64 = 18 * GiB + 3 * GiB / 4; // Nemotron's server on a 128 GB M5 Max
    const f = try fit(ram128, ready, null, false);
    try std.testing.expectEqual(f.room / 2, f.budget);
    try std.testing.expect(gibs(f.room) > 68.8 and gibs(f.room) < 68.9);
    try std.testing.expectEqual(@as(u64, 40 * GiB), (try fit(ram128, ready, 40, false)).budget);
    try std.testing.expectEqual(@as(u64, 68 * GiB), (try fit(ram128, ready, 68, false)).budget); // the old default's room
    try std.testing.expectError(error.CacheOverCap, fit(ram128, ready, 69, false));
    try std.testing.expectEqual(@as(u64, 0), (try fit(ram128, ready, 0, false)).budget);
}

test "conversation cache budget: typical footprints at 128 and 256 GiB take half the room" {
    for ([_]u64{ 128, 256 }) |ram_gib| {
        const cap = ram_gib * GiB / 100 * SHARE_PERCENT;
        const room = cap - 40 * GiB - MARGIN;
        const f = try fit(ram_gib * GiB, 40 * GiB, null, false);
        try std.testing.expectEqual(room, f.room);
        try std.testing.expectEqual(room / 2, f.budget);
        try std.testing.expectEqual(@as(u64, 8 * GiB), (try fit(ram_gib * GiB, 40 * GiB, 8, false)).budget);
        try std.testing.expectEqual(@as(u64, 0), (try fit(ram_gib * GiB, 40 * GiB, 0, false)).budget);
    }
    try std.testing.expectEqual(@as(u64, 0), defaultBudget(0));
    try std.testing.expectEqual(@as(u64, 12 * GiB), defaultBudget(12 * GiB));
    try std.testing.expectEqual(@as(u64, 16 * GiB), defaultBudget(20 * GiB));
    try std.testing.expectEqual(@as(u64, 17 * GiB), defaultBudget(34 * GiB));
}

test "a given budget that fits is kept, a larger one is refused unless the override is set" {
    const ram256: u64 = 256 * GiB;
    try std.testing.expectEqual(@as(u64, 4 * GiB), (try fit(ram256, 172 * GiB, 4, false)).budget);
    try std.testing.expectEqual(@as(u64, 0), (try fit(ram256, 172 * GiB, 0, false)).budget);
    try std.testing.expectError(error.CacheOverCap, fit(ram256, 172 * GiB, 8, false));
    try std.testing.expectError(error.CacheOverCap, fit(ram256, 172 * GiB, 16, false));
    try std.testing.expectEqual(@as(u64, 16 * GiB), (try fit(ram256, 172 * GiB, 16, true)).budget);
    try std.testing.expectEqual(@as(u64, 64 * GiB), (try fit(512 * GiB, 172 * GiB, 64, false)).budget); // a 512 GB Mac has room
}

test "a load fits only while it and the margin stay inside 70% of RAM" {
    const ram256: u64 = 256 * GiB;
    try std.testing.expect(fitsLoadLimit(172 * GiB, ram256)); // Flash Next's 6-bit checkpoint on a 256 GB M5 Ultra
    try std.testing.expect(!fitsLoadLimit(181 * GiB, ram256)); // the 6 Oct panic's load
    try std.testing.expect(fitsLoadLimit(ram256 / 100 * 70 - MARGIN, ram256));
    try std.testing.expect(!fitsLoadLimit(ram256 / 100 * 70 - MARGIN + 1, ram256));
    try std.testing.expect(!fitsLoadLimit(1, 0)); // no RAM reading: nothing fits
    try std.testing.expect(!fitsLoadLimit(16 * GiB + (5760 << 20), 32 * GiB)); // the 27B and its Neural Engine share on a 32 GB Mac
    try std.testing.expect(fitsLoadLimit(16 * GiB + (5760 << 20), 48 * GiB));
}

test "a residency set takes more only while what it holds, what joins and the margin stay inside 70% of RAM" {
    const ram256: u64 = 256 * GiB;
    const edge = ram256 / 100 * 70 - MARGIN;
    try std.testing.expect(residentFits(0, 172 * GiB, ram256)); // Flash Next 6-bit's set on a 256 GB Mac
    try std.testing.expect(residentFits(172 * GiB, edge - 172 * GiB, ram256)); // kept states up to the edge
    try std.testing.expect(!residentFits(172 * GiB, edge - 172 * GiB + 1, ram256)); // one byte past it
    try std.testing.expect(!residentFits(172 * GiB, 3 << 30, 240 * GiB)); // 3 GiB more on a 240 GiB Mac
    try std.testing.expect(!residentFits(0, 181 * GiB, ram256)); // GLM-5.3-Flash's 4-bit checkpoint, GLM_RESIDENCY
    try std.testing.expect(!residentFits(0, 1, null)); // RAM that could not be read: nothing joins
    try std.testing.expect(!residentFits(0, 1, 0));
    try std.testing.expect(!residentFits(std.math.maxInt(u64), 1, ram256)); // sums saturate, never wrap
    try std.testing.expect(residentFits(edge, 0, ram256));
}

test "under a load limit the automatic cache gets what the limit leaves, and a given one is held to the same limit" {
    // 100 GiB of RAM, a 60 GiB load limit, 50 GiB in use once the sessions are allocated (the case in review)
    const cap: u64 = 60 * GiB;
    const ready: u64 = 50 * GiB;
    const auto = try fitUnder(cap, ready, null, false);
    try std.testing.expectEqual(@as(u64, 8 * GiB), auto.budget); // 60 - 50 - 2, below the 16 GiB default
    try std.testing.expect(ready + MARGIN + auto.budget <= cap);
    try std.testing.expectEqual(DEFAULT_MINIMUM, (try fit(100 * GiB, ready, null, false)).budget); // past the limit
    try std.testing.expectEqual(@as(u64, 8 * GiB), (try fitUnder(cap, ready, 8, false)).budget);
    try std.testing.expectError(error.CacheOverCap, fitUnder(cap, ready, 16, false));
    try std.testing.expectEqual(@as(u64, 16 * GiB), (try fitUnder(cap, ready, 16, true)).budget); // the override still passes it
    // A raised limit admits an explicit cache past 70% of RAM without an override.
    const raised: u64 = 80 * GiB;
    try std.testing.expectEqual(@as(u64, 24 * GiB), (try fitUnder(raised, ready, 24, false)).budget);
    try std.testing.expectError(error.CacheOverCap, fit(100 * GiB, ready, 24, false));
    try std.testing.expectError(error.CacheOverCap, fit(100 * GiB, 60 * GiB, 16, false));
    try std.testing.expectEqual(DEFAULT_MINIMUM, (try fitUnder(raised, 60 * GiB, null, false)).budget);
}

test "the ceiling: 70% of RAM, or a load limit in GB up to RAM and the GPU's working set; bad text refused" {
    const ram256: u64 = 256 * GiB;
    const ws: u64 = 239_000_000_000;
    const d = try ceiling(ram256, ws, null);
    try std.testing.expectEqual(ram256 / 100 * 70, d.bytes);
    try std.testing.expect(!d.asked and !d.capped);
    const asked = try ceiling(ram256, ws, "215");
    try std.testing.expectEqual(@as(u64, 215_000_000_000), asked.bytes);
    try std.testing.expect(asked.asked and !asked.capped and asked.bytes > asked.default);
    try std.testing.expect((try ceiling(ram256, ws, " 300 ")).capped);
    try std.testing.expectEqual(ws, (try ceiling(ram256, ws, "300")).bytes);
    try std.testing.expectEqual(ram256 / 100 * 70, (try ceiling(ram256, ws, "  ")).bytes);
    try std.testing.expectError(error.BadLoadLimit, ceiling(ram256, ws, "lots"));
    try std.testing.expectError(error.BadLoadLimit, ceiling(ram256, ws, "0"));
    try std.testing.expectError(error.BadLoadLimit, ceiling(ram256, ws, "-4"));
}

test "the OS readings: RAM and this process's footprint" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const r = ram() orelse return error.SkipZigTest;
    const p = footprint() orelse return error.SkipZigTest;
    // hw.memsize is bytes on every Mac; the 8 GiB floor held on the large hosts but not the arm64 runner.
    try std.testing.expect(r >= GiB and p > 0 and p < r);
}

test "a host's memory counts keep the footprint, its measured peak and the limit apart" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const limit = 235 * GiB;
    const m = hostMemory(limit, false) orelse return error.SkipZigTest;
    try std.testing.expect(m.active > 0); // this test process's own footprint
    try std.testing.expect(m.peak >= m.active); // the high-water mark covers now
    try std.testing.expectEqual(limit, m.limit.?);
    try std.testing.expectEqual(@as(u64, 0), m.cache);
    try std.testing.expectEqual(@as(u64, 0), m.pinned);
    const after_reset = hostMemory(limit, true).?; // a reset starts a new peak at the footprint now
    try std.testing.expectEqual(after_reset.active, after_reset.peak); // the reset's own reading, not an older mark
    const again = hostMemory(limit, false).?;
    try std.testing.expect(again.peak >= again.active); // the mark covers the footprint now
}

test "the high-water mark rises, holds, resets and the next read climbs from the reset" {
    var mark: std.atomic.Value(u64) = .init(0);
    try std.testing.expectEqual(@as(u64, 100), peakAfter(&mark, 100, false)); // the first read is the mark
    try std.testing.expectEqual(@as(u64, 100), peakAfter(&mark, 60, false)); // a lower reading leaves the mark
    try std.testing.expectEqual(@as(u64, 120), peakAfter(&mark, 120, false)); // a higher one raises it
    try std.testing.expectEqual(@as(u64, 40), peakAfter(&mark, 40, true)); // a reset starts the mark at the reading
    try std.testing.expectEqual(@as(u64, 50), peakAfter(&mark, 50, false)); // the next read reports 50, not 120
    try std.testing.expectEqual(@as(u64, 50), peakAfter(&mark, 45, false)); // and it holds against lower readings
    try std.testing.expectEqual(@as(u64, 70), peakAfter(&mark, 70, false)); // then climbs again
}

test "a host without a footprint reading reports no memory rather than zeros" {
    if (builtin.os.tag == .macos) return error.SkipZigTest; // on macOS the reading always works
    try std.testing.expect(hostMemory(1 << 30, false) == null);
}

test "Flash Next batch retains main's session count at 128 GiB and a 30 GiB footprint" {
    const cap = 128 * GiB / 100 * SHARE_PERCENT;
    const f = try fitUnderDefault(cap, 30 * GiB, null, false, DEFAULT_MINIMUM);
    const plan = @import("flashnext_batch_budget.zig").reserve(cap, 30 * GiB, MARGIN, f.budget, false, false);
    try std.testing.expectEqual(@as(u64, 16 * GiB), f.budget);
    const old_room = cap - 30 * GiB - MARGIN - 16 * GiB;
    try std.testing.expectEqual(old_room, plan.sessions);
    const each = 76 * GiB / 10;
    try std.testing.expectEqual(@as(u64, 6), 1 + plan.sessions / each);
    try std.testing.expectEqual(1 + old_room / each, 1 + plan.sessions / each);
    try std.testing.expectEqual(@as(u64, 0), (try fitUnderDefault(cap, 30 * GiB, 0, false, DEFAULT_MINIMUM)).budget);
}

test "cache maximum: missing footprint readings retain the automatic allowance" {
    var why: []const u8 = "";
    const automatic = try budgetUnderMaximum(24 * GiB, null, false, 20 * GiB, 2 * GiB, std.testing.allocator, &why, "");
    try std.testing.expectEqual(@as(u64, 2 * GiB), automatic.budget_bytes);
    const explicit = try budgetUnderMaximum(24 * GiB, 8, true, 20 * GiB, 2 * GiB, std.testing.allocator, &why, "");
    try std.testing.expectEqual(@as(u64, 8 * GiB), explicit.budget_bytes);
    const off = try budgetUnderMaximum(24 * GiB, 0, false, 20 * GiB, 0, std.testing.allocator, &why, "");
    try std.testing.expectEqual(@as(u64, 0), off.budget_bytes);
}

test "Nemotron Metal automatic --parallel leaves prompt cache room at 48 and 64 GiB" {
    const weights: u64 = 18 * GiB + 3 * GiB / 4; // Nemotron 3.5 Lightning 30B-A3B 4-bit + MTP
    const per_stream: u64 = 470_227_968; // 7 attention+MTP caches * 2 * 2 * 65601 * 128 * 2
    const mamba_per_stream: u64 = 134_742_016; // 23 Mamba layers * (2 slots + 1 replay)
    const mamba_fixed: u64 = 223_000_000; // Pool(3, 2) spare slots and replay ids
    const scratch_fixed: u64 = @as(u64, 8192) << 18; // Metal.init wide prefill + scratch
    const unit = per_stream + mamba_per_stream;
    const auto: api.Open = .{ .dir = "", .model_type = "nemotron_h", .lanes = 64 };
    for ([_]u64{ 48 * GiB, 64 * GiB, 128 * GiB }) |total| {
        const cap = total / 100 * SHARE_PERCENT;
        const left = cap -| weights -| mamba_fixed;
        const stream_left = automaticStreamRoom(left, unit, scratch_fixed, auto);
        const served: u64 = @min(auto.lanes, @max(1, stream_left / unit));
        const loaded = weights + mamba_fixed + scratch_fixed + served * mamba_per_stream;
        const f = try fitUnder(cap, loaded + served * per_stream, null, false);
        try std.testing.expect(f.budget >= 4 * GiB);
    }
    // An explicit --prompt-cache-gib with --parallel auto reserves cache room instead of failing CacheOverCap.
    const cap64 = 64 * GiB / 100 * SHARE_PERCENT;
    const left64 = cap64 -| weights -| mamba_fixed;
    var asked = auto;
    asked.prompt_cache_gib = 16;
    const asked_left = automaticStreamRoom(left64, unit, scratch_fixed, asked);
    const asked_served: u64 = @min(asked.lanes, @max(1, asked_left / unit));
    const asked_loaded = weights + mamba_fixed + scratch_fixed + asked_served * mamba_per_stream;
    const f_asked = try fitUnder(cap64, asked_loaded + asked_served * per_stream, 16, false);
    try std.testing.expectEqual(@as(u64, 16 * GiB), f_asked.budget);
    // Explicit --parallel N and --prompt-cache-gib 0 retain full left room.
    var fixed = auto;
    fixed.lanes_fixed = true;
    try std.testing.expectEqual(left64, automaticStreamRoom(left64, unit, scratch_fixed, fixed));
    var off = auto;
    off.prompt_cache_gib = 0;
    try std.testing.expectEqual(left64, automaticStreamRoom(left64, unit, scratch_fixed, off));
}

test "Linux host footprint query needs no Metal device ABI" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    try std.testing.expectEqual(@as(?u64, null), footprint());
}
