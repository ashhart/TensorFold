//! One stream's device bytes at a rank's heads: DeltaNet conv windows and states, attention caches, the n-gram tail.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const gdn = @import("cuda_gdn.zig");
const pages = @import("cuda_pages.zig");
const Heads = @import("cuda_heads.zig").Heads;
const kv4 = @import("cuda_kv_nvfp4.zig");

const linear_n = wt.linear_n;
const attn_n = wt.attn_n;
const index_dim = wt.index_dim;
const max_tokens = wt.window;

/// One DeltaNet layer's conv window: the last taps - 1 rows of the heads' conv channels, bf16.
pub fn convBytes(h: Heads) usize {
    return (gdn.taps - 1) * h.convDim() * 2;
}

/// GDN recurrent state S storage format (`f32` = 2.0 MiB/layer, `f16`/`bf16` = 1.0 MiB/layer -> -1.92 GiB @ C64).
pub const GdnStateFmt = enum(u2) { f32 = 0, f16 = 1, bf16 = 2 };

/// One DeltaNet layer's recurrent state: a dk x dv fp32 matrix for each of the heads' value heads.
pub fn stateBytes(h: Heads) usize {
    return h.nv * gdn.dk * gdn.dv * 4;
}

/// One DeltaNet layer's recurrent state in storage format `fmt` (FP32 = 4 B/elem, FP16/BF16 = 2 B/elem).
pub fn stateBytesFmt(h: Heads, fmt: GdnStateFmt) usize {
    return h.nv * gdn.dk * gdn.dv * (if (fmt == .f32) @as(usize, 4) else 2);
}

/// One attention layer's keys (or values) for `cap` positions of the heads' KV heads.
pub fn kvBytes(cap: usize, h: Heads) usize {
    return kvBytesMode(cap, h, false);
}

pub fn kvBytesMode(cap: usize, h: Heads, nvfp4: bool) usize {
    return kv4.kvBytes(cap, h, nvfp4);
}

/// One attention layer's indexer keys for `cap` positions: whole on every rank.
pub fn indexBytes(cap: usize) usize {
    return cap * index_dim * 2;
}

/// One attention layer's pooled indexer keys for a cache of `cap` tokens: a bf16 row of 128 a block of 4.
pub fn pooledBytes(cap: usize) usize {
    return (cap + wt.index_ratio - 1) / wt.index_ratio * index_dim * 2;
}

/// Every attention layer's contiguous caches for `cap` positions: keys, values, indexer keys and pooled blocks.
fn attnBytes(cap: usize, h: Heads, nvfp4: bool) usize {
    return attn_n * (2 * kvBytesMode(cap, h, nvfp4) + indexBytes(cap) + pooledBytes(cap));
}

/// Device bytes `Engine.newSeq(cap)` allocates: conv tails, recurrent states, KV with indexer keys, the n-gram tail.
pub fn seqBytes(cap: usize, h: Heads) usize {
    return seqBytesMode(cap, h, false);
}

pub fn seqBytesMode(cap: usize, h: Heads, nvfp4: bool) usize {
    return seqBytesModeFmt(cap, h, nvfp4, .f32);
}

pub fn seqBytesModeFmt(cap: usize, h: Heads, nvfp4: bool, fmt: GdnStateFmt) usize {
    const linear = linear_n * (convBytes(h) + stateBytesFmt(h, fmt));
    return linear + attnBytes(cap, h, nvfp4) + wt.ple_tail_n * wt.wide * 2;
}

/// Contiguous storage or the page diagnostic's rounded arena and table, with every live allocation priced.
pub fn seqBytesPaged(cap: usize, tokens: usize, h: Heads) !usize {
    return seqBytesPagedModeFmt(cap, tokens, h, false, .f32);
}

pub fn seqBytesPagedMode(cap: usize, tokens: usize, h: Heads, nvfp4: bool) !usize {
    return seqBytesPagedModeFmt(cap, tokens, h, nvfp4, .f32);
}

pub fn seqBytesPagedModeFmt(cap: usize, tokens: usize, h: Heads, nvfp4: bool, fmt: GdnStateFmt) !usize {
    if (cap == 0 or cap > max_tokens) return error.BadFlashNextPageTest;
    if (tokens == 0) return seqBytesModeFmt(cap, h, nvfp4, fmt);
    // the pages hold the whole layer's KV rows (cuda_pages.zig): a rank's half heads take none
    if (!h.eql(.full)) return error.FlashNextPagesUnsupported;
    const p = try pages.checkedLayoutMode(cap, tokens, nvfp4);
    return std.math.add(usize, seqBytesModeFmt(cap, h, nvfp4, fmt) - attnBytes(cap, h, nvfp4), p.total) catch error.BadFlashNextPageTest;
}

test "a sequence's device bytes grow by the twelve attention layers' keys, values, indexer keys and pooled blocks" {
    for ([_]Heads{ .full, .half }) |h| {
        const per_token = attn_n * (2 * h.kv * wt.head_dim * 2 + index_dim * 2);
        try std.testing.expectEqual(per_token, seqBytes(6, h) - seqBytes(5, h));
        try std.testing.expectEqual(per_token + attn_n * index_dim * 2, seqBytes(5, h) - seqBytes(4, h));
        try std.testing.expect(seqBytes(max_tokens, h) > max_tokens * per_token);
    }
}

test "a stream at 65,536 tokens: 1.84 GiB with the whole layer, 1.04 GiB with a rank's half of the heads" {
    const cap = 65536;
    // 36 DeltaNet layers: 3 conv rows of 10,240 or 5,120 bf16 channels, 48 or 24 fp32 states of 128 x 128
    const full_linear: usize = 36 * (3 * 10240 * 2 + 48 * 128 * 128 * 4);
    const half_linear: usize = 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4);
    // 12 attention layers: 2 or 1 KV heads of 256 bf16 keys and values, 128 indexer keys, a pooled row a block of 4
    const full_attn: usize = 12 * (cap * (2 * 2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
    const half_attn: usize = 12 * (cap * (2 * 1 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
    const tail: usize = 9 * 4 * 2560 * 2;
    try std.testing.expectEqual(full_linear + full_attn + tail, seqBytes(cap, .full));
    try std.testing.expectEqual(half_linear + half_attn + tail, seqBytes(cap, .half));
    try std.testing.expectEqual(@as(usize, 1_977_913_344), seqBytes(cap, .full));
    try std.testing.expectEqual(@as(usize, 1_114_877_952), seqBytes(cap, .half));
    try std.testing.expectEqual(@as(usize, 30720), convBytes(.half));
    try std.testing.expectEqual(@as(usize, 1_572_864), stateBytes(.half));
    try std.testing.expectEqual(@as(usize, cap * 512), kvBytes(cap, .half));
}

test "the page diagnostic prices the whole layer's pages and refuses a rank's half of the heads" {
    try std.testing.expectEqual(seqBytes(64, .half), try seqBytesPaged(64, 0, .half));
    try std.testing.expectError(error.FlashNextPagesUnsupported, seqBytesPaged(64, 16, .half));
    try std.testing.expect(try seqBytesPaged(64, 16, .full) > 0);
    try std.testing.expectError(error.BadFlashNextPageTest, seqBytesPaged(0, 0, .half));
    // V13-F4 compact FP16 GDN state halves stateBytes -> exact linear_n * stateBytes/2 saved per stream!
    const saved_per_stream = seqBytesModeFmt(1024, .full, true, .f32) - seqBytesModeFmt(1024, .full, true, .f16);
    try std.testing.expectEqual(linear_n * (stateBytes(.full) / 2), saved_per_stream);
    try std.testing.expectEqual(stateBytesFmt(.full, .f16), stateBytesFmt(.full, .bf16));
}
