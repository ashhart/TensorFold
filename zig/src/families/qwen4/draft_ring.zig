//! Copy a forward's transient layer mixes and optional normalized readout to the per-slot draft ring.
pub fn Keeper(comptime E: type) type {
    return struct {
        const Self = @This();
        e: *E,
        items: []const E.Segment,
        pub fn attach(kp: *Self, ops: *@import("gpu_ops.zig").Ops(E.Gpu)) void {
            const e = kp.e;
            if (e.features and e.tap_count > 0) ops.taps = .{ .ptr = kp, .layers = e.tapLayers(), .keep = Self.keep, .readout = e.tap_readout, .hc_mean = e.tap_hc_mean, .keep_mean = if (e.tap_hc_mean) Self.keepMean else null };
        }
        fn keepMean(ptr: *anyopaque, layer: usize, h: E.Tensor) !void {
            const kp: *Self = @ptrCast(@alignCast(ptr));
            const e = kp.e;
            if (h.kind != .bf16 or h.width != e.c.wide()) return error.Qwen4FeatureTaps;
            for (e.tapLayers(), 0..) |tapped, k| if (tapped == layer) {
                if (comptime @hasDecl(E.Gpu, "hcStreamMean")) {
                    const mark = e.scratch.used;
                    defer e.scratch.rewind(mark) catch {};
                    const mean = try e.scratch.take(h.rows, e.c.hidden, .bf16);
                    if (!try e.gpu.hcStreamMean(h, mean, e.c.hidden, e.c.streams)) return error.Qwen4FeatureTaps;
                    return kp.keepPlane(mean, k * e.featureRows() * e.c.hidden * 2, e.c.hidden * 2);
                }
                return error.Qwen4FeatureTaps;
            };
        }
        fn keep(ptr: *anyopaque, k: usize, h: E.Tensor) !void {
            const kp: *Self = @ptrCast(@alignCast(ptr));
            const e = kp.e;
            if (h.kind != .bf16) return error.Qwen4FeatureTaps;
            if (e.tap_readout and k == e.tap_count) {
                if (h.width != e.c.wide()) return error.Qwen4FeatureTaps;
                return kp.keepPlane(h, readoutOffset(e), e.c.wide() * 2);
            }
            if (k >= e.tap_count or h.width != e.c.hidden) return error.Qwen4FeatureTaps;
            try kp.keepPlane(h, k * e.featureRows() * e.c.hidden * 2, e.c.hidden * 2);
        }
        pub fn readoutOffset(e: *const E) usize {
            return e.featureRows() * E.tapRowBytes(e.tap_count, e.c.hidden);
        }
        /// Copies each item's rows of `h` (`width` bytes a row) to its ring positions in the plane at `plane`.
        pub fn keepPlane(kp: *Self, h: E.Tensor, plane: usize, width: usize) !void {
            const e = kp.e;
            const ring = e.featureRows();
            var off: usize = 0;
            for (kp.items) |item| {
                const slot = try e.slotOf(item.state);
                const base = item.state.base_pos;
                const n = item.tokens.len;
                // At most two contiguous pieces: up to the ring's end, then from its start.
                const first = @min(n, ring - base % ring);
                try e.backend.copy(slot.rows.?, plane + (base % ring) * width, h.buffer, h.offset + off * width, first * width);
                if (n > first) try e.backend.copy(slot.rows.?, plane, h.buffer, h.offset + (off + first) * width, (n - first) * width);
                off += item.tokens.len;
            }
        }
    };
}
