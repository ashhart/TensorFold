//! Opt-in Inkling 2 Mini Metal 8-bit global KV: cache layout, budget, row codec and admission, refused until served.
const std = @import("std");
const st = @import("state.zig");
const ap = @import("attention_plan.zig");
const depth = @import("decode_depth.zig");
const plan = @import("../plan.zig");
const kv8 = @import("../cuda_kv8.zig");

/// No Metal attention kernel reads 8-bit rows yet, so every `--kv-cache fp8` open is refused before sizing.
pub const served = false;
pub const refused = "--kv-cache fp8: Inkling 2 Mini on Metal keeps BF16 KV caches until its attention kernels read 8-bit global rows; serve without it";

pub const kv_heads = st.kv_width / ap.head_dim;
/// One K or V token row: BF16 values, or E4M3 codes plus one FP32 scale per KV head (cuda_kv8's row format).
pub const bf16_row_bytes = st.kv_width * 2;
pub const code_row_bytes = st.kv_width;
pub const scale_row_bytes = kv_heads * 4;
pub const eight_row_bytes = code_row_bytes + scale_row_bytes;

comptime {
    if (kv_heads != 8 or kv_heads * ap.head_dim != st.kv_width or st.visit_slots != 48) @compileError("Inkling 2 Metal KV8 geometry drift");
}

pub const Kv = enum { bf16, global8 };

/// One visit's K and V regions; scales are present only on an 8-bit global slot, after its two code rings.
pub const Slot = struct {
    global: bool,
    ring: u32,
    key_at: usize,
    value_at: usize,
    key_scale_at: ?usize = null,
    value_scale_at: ?usize = null,

    /// Byte offset of position `pos`'s K or V row in this slot's ring.
    pub fn rowAt(s: Slot, pos: u64, value: bool, kv: Kv) usize {
        const base = if (value) s.value_at else s.key_at;
        const row: usize = if (kv == .global8 and s.global) code_row_bytes else bf16_row_bytes;
        return base + @as(usize, @intCast(pos % s.ring)) * row;
    }

    /// Byte offset of position `pos`'s K or V scales; null where the slot keeps BF16 rows.
    pub fn scaleAt(s: Slot, pos: u64, value: bool) ?usize {
        const base = (if (value) s.value_scale_at else s.key_scale_at) orelse return null;
        return base + @as(usize, @intCast(pos % s.ring)) * scale_row_bytes;
    }
};

pub const Layout = struct { slots: [st.visit_slots]Slot, bytes: usize };

/// state.Cache.init's slot walk; `.bf16` reproduces its offsets, `.global8` narrows only the global slots.
pub fn layout(capacity: usize, schedule: *const plan.Plan, kv: Kv) !Layout {
    if (capacity == 0 or capacity > depth.max_context or schedule.n_visits != st.visit_slots) return error.Inkling2CacheShape;
    var out: Layout = .{ .slots = undefined, .bytes = 0 };
    var at: usize = 0;
    for (&out.slots, 0..) |*slot, i| {
        const global = schedule.at(schedule.visit(@intCast(i)).layer).kind == .global;
        const ring = if (global) st.globalSlots(capacity) else st.sliding_ring;
        const row: usize = if (global and kv == .global8) code_row_bytes else bf16_row_bytes;
        slot.* = .{ .global = global, .ring = @intCast(ring), .key_at = at, .value_at = at + ring * row };
        at += 2 * ring * row;
        if (global and kv == .global8) {
            slot.key_scale_at = at;
            slot.value_scale_at = at + ring * scale_row_bytes;
            at += 2 * ring * scale_row_bytes;
        }
    }
    out.bytes = at;
    return out;
}

/// KV bytes for the Mini's 40 sliding and 8 global visits; `.bf16` equals state.kvBytes.
pub fn kvBytes(capacity: usize, kv: Kv) !u64 {
    if (capacity == 0 or capacity > depth.max_context) return error.Inkling2CacheShape;
    const sliding = try std.math.mul(u64, 40 * 2 * st.sliding_ring, bf16_row_bytes);
    const row: u64 = if (kv == .global8) eight_row_bytes else bf16_row_bytes;
    const global = try std.math.mul(u64, 8 * 2 * @as(u64, st.globalSlots(capacity)), row);
    return std.math.add(u64, sliding, global);
}

/// A stream's state bytes: state.cacheBytes with only the KV term narrowed.
pub fn cacheBytes(capacity: usize, kv: Kv) !u64 {
    const rest: u64 = st.conv_bytes + st.taps_bytes + st.conv_bytes + st.vocabulary * 4;
    return std.math.add(u64, try kvBytes(capacity, kv), rest);
}

/// The longest capacity whose stream state fits `room` (0: none), searched over the served context.
pub fn largestCapacity(room: u64, kv: Kv) !u32 {
    var lo: u32 = 0;
    var hi: u32 = depth.max_context;
    while (lo < hi) {
        const mid = hi - (hi - lo) / 2;
        if (try cacheBytes(mid, kv) <= room) lo = mid else hi = mid - 1;
    }
    return lo;
}

/// The family's pre-open refusal: `--kv-cache fp8` by name, before geometry or budget; any other open as before.
pub fn refusal(o: anytype) ?[]const u8 {
    return if (o.kv8 and !served) refused else null;
}

/// Fail-closed stream admission: an unserved 8-bit request first, then the cache shape, then the stream budget.
pub fn admit(kv: Kv, capacity: usize, held: u64, budget: u64) !u64 {
    if (kv == .global8 and !served) return error.Inkling2MetalKv8Unserved;
    const need = try cacheBytes(capacity, kv);
    const total = std.math.add(u64, held, need) catch return error.InklingStateFull;
    if (total > budget) return error.InklingStateFull;
    return need;
}

/// One token's K or V row as kv_width values: each KV head quantized by cuda_kv8.quantRow, scales in head order.
pub fn quantToken(row: []const f32, codes: []u8, scales: []f32) !void {
    if (row.len != st.kv_width or codes.len != st.kv_width or scales.len != kv_heads) return error.UnsupportedKvWidth;
    for (0..kv_heads) |h| {
        const span = h * ap.head_dim;
        scales[h] = try kv8.quantRow(row[span..][0..ap.head_dim], codes[span..][0..ap.head_dim]);
    }
}

/// The attention read's input for one token row: each code times its head's scale, rounded once to f32.
pub fn dequantToken(codes: []const u8, scales: []const f32, out: []f32) !void {
    if (out.len != st.kv_width or codes.len != st.kv_width or scales.len != kv_heads) return error.UnsupportedKvWidth;
    for (0..kv_heads) |h| {
        const span = h * ap.head_dim;
        try kv8.dequantRow(codes[span..][0..ap.head_dim], scales[h], out[span..][0..ap.head_dim]);
    }
}

test {
    _ = @import("kv8_global_test.zig");
}
