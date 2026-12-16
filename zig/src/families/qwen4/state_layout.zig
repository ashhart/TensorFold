//! Checked per-stream device layout: shared KV prefixes and independent recurrent, convolution and lexical frames.
const std = @import("std");
const cfg = @import("config.zig");
const loop_cfg = @import("loop4hc_config.zig");
pub const Range = struct { offset: usize = 0, bytes: usize = 0 };
pub const Layer = struct {
    conv: Range = .{},
    recurrent: Range = .{},
    ple: Range = .{},
    key: Range = .{},
    value: Range = .{},
    index: Range = .{},
    pooled: Range = .{},
    history: Range = .{},
};
fn reserve(end: *usize, count: usize, elem: usize) !Range {
    const bytes = try std.math.mul(usize, count, elem);
    const start = (try std.math.add(usize, end.*, 15)) & ~@as(usize, 15);
    end.* = try std.math.add(usize, start, bytes);
    return .{ .offset = start, .bytes = bytes };
}
fn product(values: []const usize) !usize {
    var out: usize = 1;
    for (values) |value| out = try std.math.mul(usize, out, value);
    return out;
}
pub const Layout = struct {
    layers: [cfg.max_layers]Layer = @splat(.{}),
    count: usize,
    capacity: usize,
    state_bytes: usize = 0,
    kv_bytes: usize = 0,
    history_bytes: usize = 0,
    ratio: u32,
    compact_index: bool = false,
    fn reserveLayer(out: *Layout, c: *const cfg.Config, slot: usize, phys: usize, include_ple: bool) !void {
        const layer = &out.layers[slot];
        switch (c.kinds[phys]) {
            .linear_attention => {
                layer.conv = try reserve(&out.state_bytes, try product(&.{ c.conv - 1, c.convWidth() }), 2);
                layer.recurrent = try reserve(&out.state_bytes, try product(&.{ c.value_heads, c.value_dim, c.key_dim }), 4);
            },
            .indexed_attention => {
                layer.key = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.kv_heads, c.head_dim }), 2);
                layer.value = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.kv_heads, c.head_dim }), 2);
                if (out.compact_index) {
                    if (c.index_ratio > 1) {
                        layer.index = try reserve(&out.state_bytes, try product(&.{ c.index_ratio - 1, c.index_dim }), 2);
                    }
                } else {
                    layer.index = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.index_dim }), 2);
                }
                layer.pooled = try reserve(&out.kv_bytes, try product(&.{ @max(@as(usize, 1), out.capacity / c.index_ratio), c.index_dim }), 2);
            },
        }
        if (include_ple and c.ple[phys]) {
            layer.ple = try reserve(&out.state_bytes, try product(&.{ c.ple_conv - 1, c.ngram, c.wide() }), 2);
            layer.history = try reserve(&out.history_bytes, c.ngram - 1, 4);
        }
    }
    pub fn of(c: *const cfg.Config, capacity: usize) !Layout {
        return ofMode(c, capacity, false);
    }
    /// CUDA persists only the incomplete QSA block tail per frame once completed blocks are pooled.
    pub fn ofCompact(c: *const cfg.Config, capacity: usize) !Layout {
        return ofMode(c, capacity, true);
    }
    pub fn ofMode(c: *const cfg.Config, capacity: usize, compact_index: bool) !Layout {
        if (capacity == 0 or capacity > c.context or c.index_ratio == 0) return error.Qwen4StateCapacity;
        const ratio = std.math.cast(u32, c.index_ratio) orelse return error.Qwen4StateCapacity;
        var out: Layout = .{ .count = c.layers, .capacity = capacity, .ratio = ratio, .compact_index = compact_index };
        for (0..c.layers) |i| try out.reserveLayer(c, i, i, true);
        return out;
    }
    pub fn ofSchedule(c: *const cfg.Config, schedule: *const loop_cfg.Schedule, capacity: usize) !Layout {
        if (capacity == 0 or capacity > c.context or c.index_ratio == 0) return error.Qwen4StateCapacity;
        if (schedule.len == 0 or schedule.len > cfg.max_layers) return error.Qwen4StateCapacity;
        const ratio = std.math.cast(u32, c.index_ratio) orelse return error.Qwen4StateCapacity;
        var out: Layout = .{ .count = schedule.len, .capacity = capacity, .ratio = ratio };
        for (schedule.slice(), 0..) |step, slot| {
            if (step.state_slot != slot or step.physical_layer >= c.layers) return error.Qwen4StateCapacity;
            if ((c.kinds[step.physical_layer] == .indexed_attention) != step.is_qsa) return error.Qwen4StateCapacity;
            try out.reserveLayer(c, slot, step.physical_layer, step.pass_index == 0);
        }
        return out;
    }
    /// Incomplete-block raw QSA tail range inside state_bytes when compacted, or empty when full-context.
    pub fn indexTail(l: Layout, layer: usize) Range {
        return if (l.compact_index) l.layers[layer].index else .{};
    }
    /// Full-context raw QSA range inside kv_bytes when uncompacted, or empty when compacted.
    pub fn indexKv(l: Layout, layer: usize) Range {
        return if (l.compact_index) .{} else l.layers[layer].index;
    }
    /// KV beyond the prefix and an incomplete pooled block never become part of a kept prompt state.
    pub fn savedBytes(l: Layout, c: *const cfg.Config, at: usize) !usize {
        if (at > l.capacity or l.count == 0 or l.count > cfg.max_layers) return error.Qwen4StateCapacity;
        var bytes = try std.math.add(usize, l.state_bytes, l.history_bytes);
        for (l.layers[0..l.count]) |layer| {
            if (layer.key.bytes == 0) continue;
            const keys = try product(&.{ at, c.kv_heads, c.head_dim, 4 });
            const raw = if (l.compact_index) @as(usize, 0) else try product(&.{ at, c.index_dim, 2 });
            const pool = try product(&.{ at / l.ratio, c.index_dim, 2 });
            bytes = try std.math.add(usize, bytes, try std.math.add(usize, keys, try std.math.add(usize, raw, pool)));
        }
        return bytes;
    }
    /// Persistent per-session raw QSA indexer history bytes across all indexed layers.
    pub fn rawIndexBytes(l: Layout, window: usize) !usize {
        if (window == 0 or window > 128) return error.Qwen4Window;
        var total: usize = 0;
        for (l.layers[0..l.count]) |layer| {
            if (l.compact_index) {
                total = try std.math.add(usize, total, try std.math.mul(usize, window + 2, layer.index.bytes));
            } else {
                total = try std.math.add(usize, total, layer.index.bytes);
            }
        }
        return total;
    }
    pub fn deviceBytes(l: Layout, window: usize) !usize {
        if (window == 0 or window > 128) return error.Qwen4Window;
        // One mutable frame and base/row snapshots. KV storage is shared only inside this stream.
        return std.math.add(usize, l.kv_bytes, try std.math.mul(usize, window + 2, l.state_bytes));
    }
};
