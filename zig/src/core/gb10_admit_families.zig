//! Admission specs of served families: each stream's bytes as its CUDA engine allocates them, from config geometry.
const std = @import("std");
const ga = @import("gb10_admit.zig");

/// A checkpoint's resident weights, its largest load staging buffer, and its vision tower's bytes (if any).
pub const Bytes = struct {
    weights: u64,
    load_staging: u64 = 0,
    encoder: u64 = 0,
};

fn vision(b: Bytes, v: ga.Vision) ?ga.Vision {
    if (b.encoder == 0) return null;
    var out = v;
    out.encoder = b.encoder;
    return out;
}

/// A Flash Next engine shape (flashnext/cuda_shape.zig): attention and delta layer counts, heads and the tail.
const FlashNextShape = struct { attn: u64, linear: u64, kv_heads: u64, nk: u64, nv: u64, wide: u64 };

/// `Engine.newSeq(cap)` (flashnext/cuda_seq_bytes.zig): delta conv rows and states, keys, values, index keys, the tail.
fn flashNextSeq(comptime s: FlashNextShape) fn (u32) ?u64 {
    return struct {
        fn bytes(context: u32) ?u64 {
            var sum: ga.Sum = .{};
            sum.add(&.{ s.linear, 3 * (2 * s.nk * 128 + s.nv * 128) * 2 + s.nv * 128 * 128 * 4 });
            sum.add(&.{ s.attn, context, 2 * s.kv_heads * 256 * 2 + 128 * 2 });
            sum.add(&.{ s.attn, (@as(u64, context) + 3) / 4, 128 * 2 });
            sum.add(&.{ 9, s.wide, 2 });
            return sum.total;
        }
    }.bytes;
}

/// Qwen3.8-Flash-Next 125B (`qwen4_exp`): 12 attention and 36 delta layers; 512 experts, top 10, one shared.
pub fn flashNext(b: Bytes) ga.Spec {
    return .{
        .family = "flash-next",
        .weights = b.weights,
        .load_staging = b.load_staging,
        .stream = flashNextSeq(.{ .attn = 12, .linear = 36, .kv_heads = 2, .nk = 16, .nv = 48, .wide = 10240 }),
        .max_context = 262144,
        .vision = vision(b, .{ .encoder = 0, .patch = 16, .temporal = 2, .out_hidden = 2560 }),
        .experts = .{ .routed = 512, .active = 10, .hidden = 2560, .width = 640, .shared = 1, .shared_width = 640 },
    };
}

/// The Qwen4 engine's stream (qwen4/state_layout.zig): KV, index and pooled keys, 18 state frames, bf16 logits.
fn qwen4Stream(context: u32) ?u64 {
    var sum: ga.Sum = .{};
    sum.add(&.{ 10, context, 2 * 2 * 256 * 2 + 128 * 2 });
    sum.add(&.{ 10, @max(1, context / 4), 128 * 2 });
    sum.add(&.{ 16 + 2, 30 * (3 * (2 * 16 * 128 + 32 * 128) * 2 + 32 * 128 * 128 * 4) + 3 * 3 * 2048 * 4 * 2 });
    sum.add(&.{ 248320, 2 });
    return sum.total;
}

/// Qwen4 35B-A3B (`qwen4_moe`) on the Qwen4 engine: 10 indexed and 30 delta layers; 256 experts, top 8, one shared.
pub fn qwen4(b: Bytes) ga.Spec {
    return .{
        .family = "qwen4",
        .weights = b.weights,
        .load_staging = b.load_staging,
        .stream = qwen4Stream,
        .max_context = 1048576,
        .vision = vision(b, .{ .encoder = 0, .patch = 16, .temporal = 2, .out_hidden = 2048 }),
        .experts = .{ .routed = 256, .active = 8, .hidden = 2048, .width = 512, .shared = 1, .shared_width = 512 },
    };
}

/// Inkling 2 Mini's 48 visits (inkling2/loop.zig CacheLayout): 8 global, 40 sliding rings, each visit's conv state.
pub fn inklingCaches(context: u32) ?u64 {
    var sum: ga.Sum = .{};
    sum.add(&.{ 8, ga.alignUp(context, 64) orelse return null, 2 * 8 * 128 * 2 });
    sum.add(&.{ 40, ga.alignUp(1023 + @as(u64, @min(2048, context)), 64) orelse return null, 2 * 8 * 128 * 2 });
    sum.add(&.{ 48, 3 * (2 * 8 * 128 + 2 * 2304) * 4 });
    return sum.total;
}

/// `streamBytes` (inkling2/loop_backend.zig): the cache stride, rewind sites, conv backup, 16-row history, lane rows.
fn inklingStream(context: u32) ?u64 {
    var sum: ga.Sum = .{};
    sum.add(&.{ga.alignUp(inklingCaches(context) orelse return null, 256) orelse return null});
    sum.add(&.{ 48, 4, 32 });
    sum.add(&.{ 48, 3 * (2 * 8 * 128 + 2 * 2304) * 4 });
    sum.add(&.{ 48, 2 * 8 * 128 + 2 * 2304, 16, 4 });
    sum.add(&.{200058 * 4 + 32});
    return sum.total;
}

/// Inkling 2 Mini (`inkling2_loop`), CUDA's Inkling: 24 layers, 6-17 run three times; 128 experts, top 8; text only.
pub fn inkling2(b: Bytes) ga.Spec {
    return .{
        .family = "inkling2-mini",
        .weights = b.weights,
        .load_staging = b.load_staging,
        .stream = inklingStream,
        .max_context = 1048576,
        .experts = .{ .routed = 128, .active = 8, .hidden = 2304, .width = 1152 },
    };
}

/// One GPU's unpaged bf16 GLM state (glm/cuda_state.zig stateSizes): 34 KDA layers, 11 MLA caches and the MTP's.
fn glmStream(context: u32) ?u64 {
    const cap = ga.alignUp(@as(u64, context) + 32, 64) orelse return null;
    var sum: ga.Sum = .{};
    sum.add(&.{2 * 256 + 4096 * 2});
    sum.add(&.{ 34, 3 * 3 * 8192 * 2 + 2 * 64 * 128 * 128 * 4 + 32 * (3 * 64 * 128 + 2 * 128 + 64) * 2 });
    sum.add(&.{ 34, 32, 8192 * 4 + 8192 * 2 + 8192 * 4 + 64 * 4 });
    sum.add(&.{ 12, cap, 512 * 2 });
    sum.add(&.{ 12, 2, @min(cap, 4096), 128 * 2 });
    sum.add(&.{ 12, cap / 4 + 2, 128 * 2 });
    return sum.total;
}

/// GLM-5.3-Flash (`glm5_next`): 11 sparse MLA and 34 KDA layers plus one MTP layer; 288 experts, top 8, one shared.
pub fn glm(b: Bytes) ga.Spec {
    return .{
        .family = "glm",
        .weights = b.weights,
        .load_staging = b.load_staging,
        .stream = glmStream,
        .max_context = 1048576,
        .vision = vision(b, .{ .encoder = 0, .patch = 14, .temporal = 2, .out_hidden = 4096 }),
        .experts = .{ .routed = 288, .active = 8, .hidden = 4096, .width = 2048, .shared = 1, .shared_width = 2048 },
    };
}

/// A MiniMax rank's stream (minimax_m3/cuda_engine.zig seqBytes): its KV heads and index keys, its logits share.
fn minimaxStream(context: u32) ?u64 {
    const slots = ga.alignUp(@as(u64, context) + 16, 128) orelse return null;
    var sum: ga.Sum = .{};
    sum.add(&.{ga.alignUp(ga.product(&.{ 60, slots, (2 * 2 * 128 + 128) * 2 }) orelse return null, 256) orelse return null});
    sum.add(&.{ 100096, 2 });
    return sum.total;
}

/// MiniMax-M3.1-Flash, rank 0 of the two CUDA serves: 60 sparse layers; 128 experts, top 4, one shared, half each.
pub fn minimaxM3(b: Bytes) ga.Spec {
    return .{
        .family = "minimax-m3",
        .weights = b.weights,
        .load_staging = b.load_staging,
        .stream = minimaxStream,
        .max_context = 1048576,
        .vision = vision(b, .{ .encoder = 0, .patch = 14, .temporal = 2, .out_hidden = 6144, .stream_rows = 4096 }),
        .experts = .{ .routed = 128, .active = 4, .hidden = 6144, .width = 1536, .shared = 1, .shared_width = 1536 },
    };
}

/// ERNIE's fixed stream bytes at `positions` and `chunk` (ernie5_5/pages.zig layout): HCA rings, index keys, table.
pub fn ernieFixed(positions: u32, chunk: u32) ?u64 {
    const p: u64 = positions;
    const window_ring = @min(p, @as(u64, chunk) + 127);
    const st_ring = @min(p, (@as(u64, chunk) + 254) / 128 * 128);
    var sum: ga.Sum = .{};
    sum.add(&.{ 37, p / 128 + window_ring, 512 * 2 });
    sum.add(&.{ 37, st_ring, 2 * 512 * 4 });
    sum.add(&.{ 6, p, 128 * 2 });
    sum.add(&.{ (p + 511) / 512, 4 });
    return sum.total;
}

/// An ERNIE stream at context + 8 positions and 1024-row chunks: the fixed part, its DSA latent pages, the f32 logits.
fn ernieStream(context: u32) ?u64 {
    const positions = @as(u64, context) + 8;
    if (positions > std.math.maxInt(u32)) return null;
    var sum: ga.Sum = .{};
    sum.add(&.{ernieFixed(@intCast(positions), @intCast(@min(1024, positions))) orelse return null});
    sum.add(&.{ 6, ga.alignUp(positions, 512) orelse return null, (512 + 64) * 2 });
    sum.add(&.{ 201216, 4 });
    return sum.total;
}

/// ERNIE 5.5: 6 DSA layers and 37 HCA layers of one 512-wide head; 512 experts, top 10, in a 2048 latent; one shared.
pub fn ernie55(b: Bytes) ga.Spec {
    return .{
        .family = "ernie5.5",
        .weights = b.weights,
        .load_staging = b.load_staging,
        .stream = ernieStream,
        .max_context = 1048576,
        .experts = .{ .routed = 512, .active = 10, .hidden = 4096, .latent = 2048, .width = 2048, .shared = 1, .shared_width = 2048 },
    };
}

pub const all = [_]*const fn (Bytes) ga.Spec{ flashNext, qwen4, inkling2, glm, minimaxM3, ernie55 };
