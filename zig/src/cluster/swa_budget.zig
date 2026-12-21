//! Exact hybrid, sliding-window attention (SWA), and recurrent-state KV memory reservation.
const std = @import("std");
const model = @import("model.zig");

pub const LayerKind = enum(u8) {
    full_attn,
    sliding_window,
    mla,
    recurrent,
};

/// Exact memory shape of one layer: full attention, sliding window, MLA, or fixed-size recurrent state.
pub const LayerSpec = struct {
    kind: LayerKind,
    kv_bytes_per_tok: u64 = 0,
    index_bytes_per_tok: u64 = 0,
    window_size: u64 = 0,
    recurrent_state_bytes: u64 = 0,
};

/// Sliding-window configuration attached to a model shape (periodic or explicit per-layer mask).
pub const SwaConfig = struct {
    window_size: u64 = 0,
    full_every: u32 = 0,
    use_mask: bool = false,
    swa_mask: [model.max_layers]bool = @splat(false),

    pub fn isSwaLayer(cfg: SwaConfig, layer: u32) bool {
        if (cfg.window_size == 0) return false;
        if (cfg.use_mask) return layer < model.max_layers and cfg.swa_mask[layer];
        if (cfg.full_every == 0) return false;
        return (layer + 1) % cfg.full_every != 0;
    }
};

pub const LayerNeed = struct {
    kv_bytes: u64 = 0,
    state_bytes: u64 = 0,
};

pub const Breakdown = struct {
    full_kv: u64 = 0,
    swa_kv: u64 = 0,
    mla_kv: u64 = 0,
    recurrent_state: u64 = 0,
    naive_full_kv: u64 = 0,

    pub fn totalKv(b: Breakdown) u64 {
        return b.full_kv +| b.swa_kv +| b.mla_kv;
    }

    pub fn total(b: Breakdown) u64 {
        return b.totalKv() +| b.recurrent_state;
    }

    pub fn kvBytesSaved(b: Breakdown) u64 {
        return b.naive_full_kv -| b.totalKv();
    }
};

/// Exact SWA KV token count per stream: `min(ctx, window + prefill_chunk - 1)` (saturated).
pub fn swaReservedTokens(context: u64, window_size: u64, prefill_chunk: u64) u64 {
    if (context == 0 or window_size == 0) return 0;
    const chunk: u64 = @max(prefill_chunk, 1);
    const bounded = window_size +| (chunk - 1);
    return @min(context, bounded);
}

/// Exact KV and recurrent-state byte reservation for one layer across active streams and decode rows.
pub fn reserveLayer(
    spec: LayerSpec,
    context: u64,
    prefill_chunk: u64,
    streams: u64,
    mla_streams: u64,
    recurrent_slots: u64,
) LayerNeed {
    return switch (spec.kind) {
        .full_attn => .{ .kv_bytes = spec.kv_bytes_per_tok *| context *| streams },
        .sliding_window => .{
            .kv_bytes = spec.kv_bytes_per_tok *| swaReservedTokens(context, spec.window_size, prefill_chunk) *| streams,
        },
        .mla => .{ .kv_bytes = (spec.kv_bytes_per_tok +| spec.index_bytes_per_tok) *| context *| mla_streams },
        .recurrent => .{ .state_bytes = spec.recurrent_state_bytes *| recurrent_slots },
    };
}

/// Exact reservation breakdown across all layers of a hybrid/SWA/MLA/recurrent model.
pub fn reserveModel(
    layers: []const LayerSpec,
    context: u64,
    prefill_chunk: u64,
    streams: u64,
    mla_streams: u64,
    recurrent_slots: u64,
) Breakdown {
    var b: Breakdown = .{};
    for (layers) |layer| {
        const need = reserveLayer(layer, context, prefill_chunk, streams, mla_streams, recurrent_slots);
        switch (layer.kind) {
            .full_attn => {
                b.full_kv +|= need.kv_bytes;
                b.naive_full_kv +|= need.kv_bytes;
            },
            .sliding_window => {
                b.swa_kv +|= need.kv_bytes;
                b.naive_full_kv +|= layer.kv_bytes_per_tok *| context *| streams;
            },
            .mla => {
                b.mla_kv +|= need.kv_bytes;
                b.naive_full_kv +|= need.kv_bytes;
            },
            .recurrent => {
                b.recurrent_state +|= need.state_bytes;
            },
        }
    }
    return b;
}

/// Map one layer of a cluster `model.Shape` plus SWA config into a `LayerSpec`.
pub fn specFromShape(s: *const model.Shape, layer: u32, swa: SwaConfig) LayerSpec {
    return switch (s.kind(layer)) {
        .mla => .{
            .kind = .mla,
            .kv_bytes_per_tok = s.kvPerToken(layer),
            .index_bytes_per_tok = s.indexPerToken(layer),
        },
        .linear => .{
            .kind = .recurrent,
            .recurrent_state_bytes = s.statePerStream(layer),
        },
        .gqa => if (swa.isSwaLayer(layer)) .{
            .kind = .sliding_window,
            .kv_bytes_per_tok = s.kvPerToken(layer),
            .window_size = swa.window_size,
        } else .{
            .kind = .full_attn,
            .kv_bytes_per_tok = s.kvPerToken(layer),
        },
    };
}

test "exact SWA token reservation matches min(ctx, window + prefill_chunk - 1) across edge cases" {
    try std.testing.expectEqual(@as(u64, 0), swaReservedTokens(0, 4096, 512));
    try std.testing.expectEqual(@as(u64, 0), swaReservedTokens(32768, 0, 512));
    try std.testing.expectEqual(@as(u64, 4096), swaReservedTokens(32768, 4096, 1));
    try std.testing.expectEqual(@as(u64, 4096), swaReservedTokens(32768, 4096, 0));
    try std.testing.expectEqual(@as(u64, 4607), swaReservedTokens(32768, 4096, 512));
    try std.testing.expectEqual(@as(u64, 2048), swaReservedTokens(2048, 4096, 512));
    try std.testing.expectEqual(@as(u64, 4607), swaReservedTokens(4607, 4096, 512));
    try std.testing.expectEqual(@as(u64, 1000), swaReservedTokens(1000, std.math.maxInt(u64), 512));
}

test "hybrid full + SWA + recurrent model saves over 2x KV at 32K while recurrent state stays context-invariant" {
    var layers: [32]LayerSpec = undefined;
    const kv_per_tok: u64 = 2 * 8 * 256 * 2;
    const state_per_slot: u64 = 4 << 20;
    for (&layers, 0..) |*l, i| {
        if (i % 8 == 7) {
            l.* = .{ .kind = .full_attn, .kv_bytes_per_tok = kv_per_tok };
        } else if (i % 4 == 0) {
            l.* = .{ .kind = .recurrent, .recurrent_state_bytes = state_per_slot };
        } else {
            l.* = .{ .kind = .sliding_window, .kv_bytes_per_tok = kv_per_tok, .window_size = 4096 };
        }
    }

    const r32k = reserveModel(&layers, 32768, 512, 4, 4, 4);
    const r128k = reserveModel(&layers, 131072, 512, 4, 4, 4);

    // Recurrent layers consume fixed bytes regardless of context length.
    try std.testing.expectEqual(r32k.recurrent_state, r128k.recurrent_state);
    try std.testing.expectEqual(@as(u64, 8 * 4 * state_per_slot), r32k.recurrent_state);

    // SWA layers cap at 4607 tokens for both 32K and 128K contexts.
    try std.testing.expectEqual(r32k.swa_kv, r128k.swa_kv);
    try std.testing.expectEqual(@as(u64, 20 * kv_per_tok * 4607 * 4), r32k.swa_kv);
    try std.testing.expectEqual(@as(u64, 4 * kv_per_tok * 32768 * 4), r32k.full_kv);

    // Naive full-context sizing over-allocates by more than 2x at 32K context.
    try std.testing.expect(r32k.naive_full_kv > r32k.totalKv() * 2);
    try std.testing.expect(r32k.kvBytesSaved() > r32k.totalKv());
}

test "Breakdown totalKv and total saturate instead of overflowing or wrapping on extreme byte sums" {
    const max = std.math.maxInt(u64);
    const b: Breakdown = .{
        .full_kv = max,
        .swa_kv = 1,
        .mla_kv = 1024,
        .recurrent_state = 64,
        .naive_full_kv = max,
    };
    try std.testing.expectEqual(max, b.totalKv());
    try std.testing.expectEqual(max, b.total());
    try std.testing.expectEqual(@as(u64, 0), b.kvBytesSaved());

    const extreme = [_]LayerSpec{
        .{ .kind = .full_attn, .kv_bytes_per_tok = max },
        .{ .kind = .sliding_window, .kv_bytes_per_tok = max, .window_size = 4096 },
        .{ .kind = .recurrent, .recurrent_state_bytes = max },
    };
    const res = reserveModel(&extreme, 32768, 512, 4, 4, 4);
    try std.testing.expectEqual(max, res.totalKv());
    try std.testing.expectEqual(max, res.total());
}
