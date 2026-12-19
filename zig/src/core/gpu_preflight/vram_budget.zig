//! VRAM limit planner: cap TensorFold's own footprint, or reserve part of the free VRAM, with exact KV sizing.
const std = @import("std");

/// `occupied_cap` bounds our own total use, so KV size does not depend on who started first.
pub const MemoryLimitMode = union(enum) {
    occupied_cap: u64,
    free_reserve: u64,
};

/// Device memory at startup, before TensorFold allocates; `co_resident_bytes` is held by other processes.
pub const Snapshot = struct {
    total_bytes: u64,
    free_bytes: u64,
    co_resident_bytes: u64,
};

/// What the model needs: fixed bytes plus KV bytes per token, allocated in pages of `kv_page_tokens`.
pub const Need = struct {
    weights_bytes: u64,
    scratch_bytes: u64,
    kv_bytes_per_token: u64,
    kv_page_tokens: u64 = 1,
    min_kv_tokens: u64 = 1,
    max_kv_tokens: u64 = std.math.maxInt(u64),
};

pub const Refusal = enum {
    none,
    cap_exceeds_free,
    reserve_exceeds_free,
    fixed_exceeds_budget,
    kv_below_minimum,
};

pub const Plan = struct {
    mode: MemoryLimitMode,
    budget_bytes: u64 = 0,
    fixed_bytes: u64 = 0,
    kv_tokens: u64 = 0,
    kv_bytes: u64 = 0,
    own_bytes: u64 = 0,
    headroom_bytes: u64 = 0,
    refusal: Refusal = .none,
    shortfall_bytes: u64 = 0,
    co_resident_warning: bool = false,

    pub fn ok(self: Plan) bool {
        return self.refusal == .none;
    }
};

pub const Error = error{ Overflow, InvalidSnapshot, InvalidNeed, InvalidLimit };

fn add(a: u64, b: u64) error{Overflow}!u64 {
    return std.math.add(u64, a, b);
}

fn mul(a: u64, b: u64) error{Overflow}!u64 {
    return std.math.mul(u64, a, b);
}

fn ceilPage(tokens: u64, page: u64) error{Overflow}!u64 {
    const pages = tokens / page + @intFromBool(tokens % page != 0);
    return mul(pages, page);
}

fn validate(mode: MemoryLimitMode, snap: Snapshot, need: Need) Error!void {
    switch (mode) {
        .occupied_cap, .free_reserve => |v| if (v == 0) return error.InvalidLimit,
    }
    if (snap.free_bytes > snap.total_bytes) return error.InvalidSnapshot;
    if (snap.co_resident_bytes > snap.total_bytes - snap.free_bytes) return error.InvalidSnapshot;
    if (need.kv_bytes_per_token == 0 or need.kv_page_tokens == 0) return error.InvalidNeed;
    const top = need.max_kv_tokens - need.max_kv_tokens % need.kv_page_tokens;
    if (need.min_kv_tokens == 0 or top < need.min_kv_tokens) return error.InvalidNeed;
}

/// Sizes KV for `mode`. A refusal is data, not an error: it names the limit and the exact bytes short.
pub fn plan(mode: MemoryLimitMode, snap: Snapshot, need: Need) Error!Plan {
    try validate(mode, snap, need);
    const fixed = try add(need.weights_bytes, need.scratch_bytes);
    var p: Plan = .{ .mode = mode, .fixed_bytes = fixed };
    switch (mode) {
        .occupied_cap => |cap| {
            if (cap > snap.free_bytes) {
                p.refusal = .cap_exceeds_free;
                p.shortfall_bytes = cap - snap.free_bytes;
                return p;
            }
            p.budget_bytes = cap;
        },
        .free_reserve => |reserve| {
            p.co_resident_warning = snap.co_resident_bytes > 0;
            if (reserve > snap.free_bytes) {
                p.refusal = .reserve_exceeds_free;
                p.shortfall_bytes = reserve - snap.free_bytes;
                return p;
            }
            p.budget_bytes = snap.free_bytes - reserve;
        },
    }
    if (fixed > p.budget_bytes) {
        p.refusal = .fixed_exceeds_budget;
        p.shortfall_bytes = fixed - p.budget_bytes;
        return p;
    }
    const room = p.budget_bytes - fixed;
    const fit = @min(room / need.kv_bytes_per_token, need.max_kv_tokens);
    const tokens = fit - fit % need.kv_page_tokens;
    if (tokens < need.min_kv_tokens) {
        const want = try mul(try ceilPage(need.min_kv_tokens, need.kv_page_tokens), need.kv_bytes_per_token);
        p.refusal = .kv_below_minimum;
        p.shortfall_bytes = want - room;
        return p;
    }
    p.kv_tokens = tokens;
    p.kv_bytes = tokens * need.kv_bytes_per_token;
    p.own_bytes = fixed + p.kv_bytes;
    p.headroom_bytes = snap.free_bytes - p.own_bytes;
    return p;
}

/// One-line diagnostic with exact byte counts; refusals name the limit to change.
pub fn describe(p: Plan, snap: Snapshot, buf: []u8) error{NoSpaceLeft}![]const u8 {
    const limit: u64 = switch (p.mode) {
        .occupied_cap, .free_reserve => |v| v,
    };
    const name = if (p.mode == .occupied_cap) "--vram-cap" else "reserve";
    const note = if (p.co_resident_warning) co_resident_note else "";
    const f = std.fmt.bufPrint;
    return switch (p.refusal) {
        .none => f(buf, "{s} {d}: {d} KV tokens ({d} bytes), {d} bytes in use, {d} bytes free after load{s}", .{
            name,
            limit,
            p.kv_tokens,
            p.kv_bytes,
            p.own_bytes,
            p.headroom_bytes,
            note,
        }),
        .cap_exceeds_free, .reserve_exceeds_free => f(buf, "{s} {d} exceeds free VRAM {d} by {d} bytes{s}", .{
            name,
            limit,
            snap.free_bytes,
            p.shortfall_bytes,
            note,
        }),
        .fixed_exceeds_budget => f(buf, fixed_text, .{
            name,
            limit,
            p.budget_bytes,
            p.fixed_bytes,
            p.shortfall_bytes,
            note,
        }),
        .kv_below_minimum => f(buf, "{s} {d} leaves no room for the minimum KV cache: short by {d} bytes{s}", .{
            name,
            limit,
            p.shortfall_bytes,
            note,
        }),
    };
}

const fixed_text = "{s} {d} leaves {d} bytes, weights and scratch need {d}: short by {d} bytes{s}";

/// Appended when a free-VRAM reserve is used while other processes hold VRAM.
pub const co_resident_note = "; other processes hold VRAM, so KV size depends on start order: use --vram-cap";

pub const ParseError = error{ InvalidSize, ZeroSize, NegativeCap, Overflow };

/// `<digits>[K|M|G|T]` in binary units, either case; signs, blanks, `_`, fractions and other suffixes are invalid.
pub fn parseSize(text: []const u8) ParseError!u64 {
    if (text.len == 0) return error.InvalidSize;
    const shift: u6 = switch (text[text.len - 1]) {
        'k', 'K' => 10,
        'm', 'M' => 20,
        'g', 'G' => 30,
        't', 'T' => 40,
        '0'...'9' => 0,
        else => return error.InvalidSize,
    };
    const body = if (shift == 0) text else text[0 .. text.len - 1];
    if (body.len == 0) return error.InvalidSize;
    var n: u64 = 0;
    for (body) |c| {
        if (c < '0' or c > '9') return error.InvalidSize;
        n = try add(try mul(n, 10), c - '0');
    }
    if (n == 0) return error.ZeroSize;
    return mul(n, @as(u64, 1) << shift);
}

/// `--vram-cap` value: a positive size; a leading `-` is refused rather than read as a reserve.
pub fn parseCap(text: []const u8) ParseError!u64 {
    if (text.len > 0 and text[0] == '-') return error.NegativeCap;
    return parseSize(text);
}

/// `82G` caps our own footprint; `-13G` keeps 13 GiB of the free VRAM unused.
pub fn parseLimit(text: []const u8) ParseError!MemoryLimitMode {
    if (text.len > 0 and text[0] == '-') return .{ .free_reserve = try parseSize(text[1..]) };
    return .{ .occupied_cap = try parseSize(text) };
}

test "plan fills the cap exactly when pages divide the room" {
    const gib: u64 = 1 << 30;
    const snap: Snapshot = .{ .total_bytes = 24 * gib, .free_bytes = 20 * gib, .co_resident_bytes = 4 * gib };
    const need: Need = .{ .weights_bytes = 6 * gib, .scratch_bytes = gib, .kv_bytes_per_token = 1 << 20 };
    const p = try plan(.{ .occupied_cap = 10 * gib }, snap, need);
    try std.testing.expectEqual(@as(u64, 3072), p.kv_tokens);
    try std.testing.expectEqual(10 * gib, p.own_bytes);
    try std.testing.expectEqual(10 * gib, p.headroom_bytes);
}
