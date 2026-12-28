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
    ratio: usize,
    fn reserveLayer(out: *Layout, c: *const cfg.Config, slot: usize, phys: usize, include_ple: bool, separate_recurrent: bool, recurrent_end: *usize) !void {
        const layer = &out.layers[slot];
        switch (c.kinds[phys]) {
            .linear_attention => {
                layer.conv = try reserve(&out.state_bytes, try product(&.{ c.conv - 1, c.convWidth() }), 2);
                layer.recurrent = try reserve(if (separate_recurrent) recurrent_end else &out.state_bytes, try product(&.{ c.value_heads, c.value_dim, c.key_dim }), 4);
            },
            .indexed_attention => {
                layer.key = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.kv_heads, c.head_dim }), 2);
                layer.value = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.kv_heads, c.head_dim }), 2);
                layer.index = try reserve(&out.kv_bytes, try product(&.{ out.capacity, c.index_dim }), 2);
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
    /// CUDA keeps recurrent FP32 frames in a rotating pair and bounds rollback projections to the state window.
    pub fn ofCuda(c: *const cfg.Config, capacity: usize) !Layout {
        return ofModeWindow(c, capacity, true, 16);
    }
    pub fn ofMode(c: *const cfg.Config, capacity: usize, separate_recurrent: bool) !Layout {
        return ofModeWindow(c, capacity, separate_recurrent, 0);
    }
    pub fn ofModeWindow(c: *const cfg.Config, capacity: usize, separate_recurrent: bool, rollback_window: usize) !Layout {
        if (capacity == 0 or capacity > c.context) return error.Qwen4StateCapacity;
        if ((!separate_recurrent and rollback_window != 0) or rollback_window > 128) return error.Qwen4Window;
        var out: Layout = .{ .count = c.layers, .capacity = capacity, .ratio = c.index_ratio };
        var recurrent_end: usize = 0;
        for (0..c.layers) |i| try out.reserveLayer(c, i, i, true, separate_recurrent, &recurrent_end);
        return out;
    }
    pub fn ofSchedule(c: *const cfg.Config, schedule: *const loop_cfg.Schedule, capacity: usize) !Layout {
        if (capacity == 0 or capacity > c.context) return error.Qwen4StateCapacity;
        if (schedule.len == 0 or schedule.len > cfg.max_layers) return error.Qwen4StateCapacity;
        var out: Layout = .{ .count = schedule.len, .capacity = capacity, .ratio = c.index_ratio };
        var recurrent_end: usize = 0;
        for (schedule.slice(), 0..) |step, slot| {
            if (step.state_slot != slot or step.physical_layer >= c.layers) return error.Qwen4StateCapacity;
            if ((c.kinds[step.physical_layer] == .indexed_attention) != step.is_qsa) return error.Qwen4StateCapacity;
            try out.reserveLayer(c, slot, step.physical_layer, step.pass_index == 0, false, &recurrent_end);
        }
        return out;
    }
    /// KV beyond the prefix and an incomplete pooled block never become part of a kept prompt state.
    pub fn savedBytes(l: Layout, c: *const cfg.Config, at: usize) !usize {
        if (at > l.capacity or l.count == 0 or l.count > cfg.max_layers) return error.Qwen4StateCapacity;
        var bytes = try std.math.add(usize, l.state_bytes, l.history_bytes);
        for (l.layers[0..l.count], 0..) |layer, i| {
            _ = i;
            if (layer.key.bytes == 0) continue;
            const keys = try product(&.{ at, c.kv_heads, c.head_dim, 4 });
            const raw = try product(&.{ at, c.index_dim, 2 });
            const pool = try product(&.{ at / l.ratio, c.index_dim, 2 });
            bytes = try std.math.add(usize, bytes, try std.math.add(usize, keys, try std.math.add(usize, raw, pool)));
        }
        return bytes;
    }
    pub fn deviceBytes(l: Layout, window: usize) !usize {
        if (window == 0 or window > 128) return error.Qwen4Window;
        return l.frameBytes(window);
    }
    /// Full device reservation for the optional split recurrent-frame owner.
    pub fn rotatedDeviceBytes(l: Layout, c: *const cfg.Config, window: usize, rollback_window: usize) !usize {
        if (window == 0 or window > 128 or rollback_window > window) return error.Qwen4Window;
        const recurrent = try l.recurrentPayloadBytes();
        const base = try l.frameBytes(window);
        const pair = try std.math.mul(usize, 2, recurrent);
        return std.math.add(usize, try std.math.add(usize, base, pair), try l.gdnProjectionBytes(c, window, rollback_window));
    }
    pub fn frameBytes(l: Layout, window: usize) !usize {
        return std.math.add(usize, l.kv_bytes, try std.math.mul(usize, window + 2, l.state_bytes));
    }
    /// Full acceptance already has its candidate recurrent state, so replay needs projections only for W-1 rows.
    pub fn gdnProjectionRows(window: usize, rollback_window: usize) usize {
        return @min(window -| 1, rollback_window);
    }
    /// Logical recurrent payload, independent of whether its bytes share the ordinary state frames.
    pub fn recurrentPayloadBytes(l: Layout) !usize {
        var bytes: usize = 0;
        for (l.layers[0..l.count]) |layer| bytes = try std.math.add(usize, bytes, layer.recurrent.bytes);
        return bytes;
    }
    /// Each layer owns a contiguous window of packed GDN projections, aligned to the device copy granularity.
    pub fn gdnProjectionRowBytes(c: *const cfg.Config) !usize {
        const channels = try std.math.add(usize, try product(&.{ 2, c.key_heads, c.key_dim }), try product(&.{ c.value_heads, c.value_dim }));
        const projection = try std.math.add(usize, channels, try std.math.add(usize, try product(&.{ c.value_heads, c.value_dim }), try product(&.{ 2, c.value_heads })));
        return std.math.mul(usize, projection, 2);
    }
    pub fn gdnProjectionBytes(l: Layout, c: *const cfg.Config, window: usize, rollback_window: usize) !usize {
        const rows = gdnProjectionRows(window, rollback_window);
        if (rows == 0) return 0;
        const per_row = try gdnProjectionRowBytes(c);
        var bytes: usize = 0;
        for (l.layers[0..l.count]) |layer| if (layer.recurrent.bytes != 0) {
            bytes = (try std.math.add(usize, bytes, 15)) & ~@as(usize, 15);
            bytes = try std.math.add(usize, bytes, try std.math.mul(usize, rows, per_row));
        };
        return bytes;
    }
    pub fn gdnProjectionOffset(l: Layout, c: *const cfg.Config, window: usize, rollback_window: usize, layer_index: usize) !usize {
        if (layer_index >= l.count or l.layers[layer_index].recurrent.bytes == 0) return error.Qwen4StateRange;
        const rows = gdnProjectionRows(window, rollback_window);
        if (rows == 0) return error.Qwen4StateRange;
        const per_row = try gdnProjectionRowBytes(c);
        var offset: usize = 0;
        for (l.layers[0..layer_index]) |layer| if (layer.recurrent.bytes != 0) {
            offset = (try std.math.add(usize, offset, 15)) & ~@as(usize, 15);
            offset = try std.math.add(usize, offset, try std.math.mul(usize, rows, per_row));
        };
        return (try std.math.add(usize, offset, 15)) & ~@as(usize, 15);
    }
};
