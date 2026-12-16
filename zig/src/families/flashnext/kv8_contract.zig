//! Flash Next qwen4_moe's opt-in e4m3 KV cache (#8042): layout, codec, admission; host contract, no kernel reads it.
const std = @import("std");
const shape = @import("cuda_shape.zig");

/// The attention cache's storage: bf16 (the default, today's pages) or e4m3 keys and values with f32 scales.
pub const Format = enum { bf16, fp8 };

/// Largest finite e4m3 magnitude (code 0x7e); 0x7f is NaN and there are no infinities.
pub const e4m3_max: f32 = 448;

/// Smallest row scale: an all-subnormal bf16 row keeps a finite scale and a finite inverse.
pub const min_scale: f32 = 0x1p-126;

/// False until a kernel reads the fp8 layout and device gates qualify it: `admit` refuses fp8 until then.
pub const kernels_ready = false;

/// The attention geometry a cache stores, from a compiled shape.
pub const Geom = struct {
    kv_heads: usize,
    head_dim: usize,
    index_dim: usize,
    index_ratio: usize,
    attn_n: usize,
    window: usize,

    pub fn of(s: shape.Shape) Geom {
        return .{ .kv_heads = s.kv_heads, .head_dim = s.head_dim, .index_dim = s.index_dim, .index_ratio = s.index_ratio, .attn_n = s.attn_n, .window = s.window };
    }
};

/// A layer's parts in page order; the scale parts are empty under bf16, the indexer's parts stay bf16 under fp8.
pub const Part = enum { key, key_scale, value, value_scale, index, pooled };

const parts = [_]Part{ .key, .key_scale, .value, .value_scale, .index, .pooled };

/// Bytes one position's row of `part` takes (a block's for pooled): codes are head-major, one f32 scale a head.
pub fn rowBytes(g: Geom, f: Format, part: Part) usize {
    return switch (part) {
        .key, .value => g.kv_heads * g.head_dim * @as(usize, if (f == .fp8) 1 else 2),
        .key_scale, .value_scale => if (f == .fp8) g.kv_heads * 4 else 0,
        .index, .pooled => g.index_dim * 2,
    };
}

/// Rows of `part` a page of `tokens` positions holds.
pub fn rows(g: Geom, part: Part, tokens: usize) usize {
    return if (part == .pooled) tokens / g.index_ratio else tokens;
}

/// Bytes one attention layer's share of a page of `tokens` positions takes.
pub fn layerBytes(g: Geom, f: Format, tokens: usize) usize {
    var n: usize = 0;
    for (parts) |p| n += rowBytes(g, f, p) * rows(g, p, tokens);
    return n;
}

/// Bytes a page of `tokens` positions takes over `layers` attention layers.
pub fn pageBytes(g: Geom, f: Format, tokens: usize, layers: usize) usize {
    return layers * layerBytes(g, f, tokens);
}

/// Where `part` of attention layer `layer` starts inside a page of `tokens` positions.
pub fn offset(g: Geom, f: Format, tokens: usize, layer: usize, part: Part) usize {
    var start = layer * layerBytes(g, f, tokens);
    for (parts) |p| {
        if (p == part) break;
        start += rowBytes(g, f, p) * rows(g, p, tokens);
    }
    return start;
}

/// Byte where head `head` of row `row` of `part` starts: its codes for key/value, its scale for the scale parts.
pub fn at(g: Geom, f: Format, tokens: usize, layer: usize, part: Part, row: usize, head: usize) usize {
    const per_head = rowBytes(g, f, part) / g.kv_heads;
    return offset(g, f, tokens, layer, part) + row * rowBytes(g, f, part) + head * per_head;
}

/// A page size the fp8 layout takes: whole indexer blocks within the window, as the bf16 pages take.
pub fn validTokens(g: Geom, tokens: usize) bool {
    return tokens > 0 and tokens <= g.window and tokens <= std.math.maxInt(c_int) and tokens % g.index_ratio == 0;
}

/// `x` as e4m3: round to nearest, ties to even, saturating at 448; NaN gives 0x7f with x's sign.
pub fn encode(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    if (std.math.isNan(x)) return sign | 0x7f;
    const a = @abs(x);
    if (a >= e4m3_max) return sign | 0x7e;
    if (a < 0x1p-6) { // subnormal codes step by 2^-9; a * 512 and its parts are exact in f32
        const t = a * 512;
        const q = @floor(t);
        const r = t - q;
        const up = r > 0.5 or (r == 0.5 and @mod(q, 2) == 1);
        return sign | (@as(u8, @intFromFloat(q)) + @intFromBool(up));
    }
    // f32 exponent and top three mantissa bits, rounded to nearest even at bit 20; e4m3's bias is 120 below f32's
    const b: u32 = @bitCast(a);
    const r = b + 0x7ffff + ((b >> 20) & 1);
    return sign | @as(u8, @intCast((r >> 20) - (120 << 3)));
}

/// The value of e4m3 code `c`; NaN for 0x7f and 0xff.
pub fn decode(c: u8) f32 {
    if (c & 0x7f == 0x7f) return std.math.nan(f32);
    const e: u5 = @intCast((c >> 3) & 0xf);
    const m: f32 = @floatFromInt(c & 7);
    const v = if (e == 0) m * 0x1p-9 else (8 + m) * @as(f32, @floatFromInt(@as(u32, 1) << e)) * 0x1p-10;
    return if (c & 0x80 != 0) -v else v;
}

/// A bf16 value from its bits.
pub fn bf(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// One head's bf16 row as e4m3 codes in `out`; returns its scale (amax / 448), the value a code's e4m3 multiplies.
pub fn packRow(row: []const u16, out: []u8) error{ BadRow, NonFiniteRow }!f32 {
    if (row.len == 0 or row.len != out.len) return error.BadRow;
    var amax: f32 = 0;
    for (row) |x| {
        const v = bf(x);
        if (!std.math.isFinite(v)) return error.NonFiniteRow;
        amax = @max(amax, @abs(v));
    }
    if (amax == 0) {
        for (row, out) |x, *c| c.* = encode(bf(x));
        return 1;
    }
    var scale = amax / e4m3_max;
    var inv = e4m3_max / amax;
    if (scale < min_scale) {
        scale = min_scale;
        inv = 1 / min_scale;
    }
    for (row, out) |x, *c| c.* = encode(bf(x) * inv);
    return scale;
}

/// A stored code's value under its row's scale, as a reader dequantizes it.
pub fn unpack(c: u8, scale: f32) f32 {
    return decode(c) * scale;
}

/// One stream's attention cache in both formats, and what fp8 saves, at `context` positions.
pub const Estimate = struct { bf16: u64, fp8: u64, saved: u64, saved_permille: u32 };

/// `page_tokens` 0: contiguous caches (context rounded up to whole indexer blocks); `fixed`: a stream's other bytes.
pub fn estimate(g: Geom, context: usize, page_tokens: usize, layers: usize, fixed: u64) error{BadEstimate}!Estimate {
    if (context == 0 or context > g.window or layers == 0) return error.BadEstimate;
    if (page_tokens != 0 and !validTokens(g, page_tokens)) return error.BadEstimate;
    const blocks = std.math.divCeil(usize, context, g.index_ratio) catch unreachable;
    const per = if (page_tokens == 0) blocks * g.index_ratio else page_tokens;
    const count: u64 = if (page_tokens == 0) 1 else std.math.divCeil(usize, context, page_tokens) catch unreachable;
    const b = try bytesOf(count, pageBytes(g, .bf16, per, layers), fixed);
    const f = try bytesOf(count, pageBytes(g, .fp8, per, layers), fixed);
    return .{ .bf16 = b, .fp8 = f, .saved = b - f, .saved_permille = @intCast(@as(u128, b - f) * 1000 / b) };
}

fn bytesOf(count: u64, page: usize, fixed: u64) error{BadEstimate}!u64 {
    const arena = std.math.mul(u64, count, page) catch return error.BadEstimate;
    return std.math.add(u64, arena, fixed) catch return error.BadEstimate;
}

/// Why an fp8 request is refused before open, in the order `admit` checks.
pub const Refusal = enum { family, page_tokens, capacity, kernels };

/// What an open may build: the format and its page bytes (`tokens` 0: contiguous caches of `capacity` positions).
pub const Plan = struct { format: Format, page_bytes: usize };

pub const Admission = union(enum) { open: Plan, refuse: Refusal };

/// The pre-open seam: bf16 answers today's bytes and nothing else is consulted; fp8 is checked in Refusal's order.
pub fn admit(s: shape.Shape, f: Format, capacity: usize, tokens: usize, drafts: bool) Admission {
    const g = Geom.of(s);
    const layers = g.attn_n + @intFromBool(drafts);
    const per = if (tokens == 0) capacity else tokens;
    if (f == .bf16) return .{ .open = .{ .format = .bf16, .page_bytes = pageBytes(g, .bf16, per, layers) } };
    if (!shape.isQwen4Moe(s)) return .{ .refuse = .family };
    if (tokens != 0 and !validTokens(g, tokens)) return .{ .refuse = .page_tokens };
    if (capacity == 0 or capacity > g.window) return .{ .refuse = .capacity };
    if (!kernels_ready) return .{ .refuse = .kernels };
    return .{ .open = .{ .format = .fp8, .page_bytes = pageBytes(g, .fp8, per, layers) } };
}

/// The refusal's text for the server's startup error.
pub fn text(r: Refusal) []const u8 {
    return switch (r) {
        .family => "--kv-cache fp8: only Flash Next qwen4_moe has an e4m3 cache contract; serve without it",
        .page_tokens => "--kv-cache fp8: TF_FLASHNEXT_KV_PAGES must be whole indexer blocks within the window",
        .capacity => "--kv-cache fp8: the context must be between 1 and the model's window",
        .kernels => "--kv-cache fp8: Flash Next qwen4_moe's e4m3 cache has a host contract only, no kernels yet; serve without it",
    };
}
