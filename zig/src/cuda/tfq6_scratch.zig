//! TFQ scratch reservation for dense and expert launches.
const std = @import("std");
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const moe_rt = @import("tfq6_moe.zig");
const Kernels = @import("tfq6.zig").Kernels;

pub const Methods = struct {
    pub fn reserve(k: *Kernels, max_x_i8_elems: usize, max_partials_floats: usize) !void {
        if (max_x_i8_elems > k.x_i8_elems) {
            const aligned = std.mem.alignForward(usize, max_x_i8_elems, 128);
            const sc_need = aligned / 128;
            var bi = try DeviceBuffer.alloc(k.d, aligned);
            errdefer bi.free();
            var bs = try DeviceBuffer.alloc(k.d, try std.math.mul(usize, sc_need, 4));
            errdefer bs.free();
            if (k.x_i8 != null or k.x_sc != null) try k.d.synchronize();
            if (k.x_i8) |*old| old.free();
            if (k.x_sc) |*old| old.free();
            k.x_i8 = bi;
            k.x_i8_elems = aligned;
            k.x_sc = bs;
            k.x_sc_floats = sc_need;
        }
        if (max_partials_floats > k.partials_floats) {
            var buf = try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_partials_floats, 4));
            errdefer buf.free();
            if (k.partials != null) try k.d.synchronize();
            if (k.partials) |*old| old.free();
            k.partials = buf;
            k.partials_floats = max_partials_floats;
        }
    }

    pub fn reserveMoeBatch(k: *Kernels, max_slots: usize) !void {
        if (max_slots > k.moe_batch_slots) {
            var buf = try DeviceBuffer.alloc(k.d, try moe_rt.batchScratchBytes(max_slots));
            errdefer buf.free();
            if (k.moe_batch != null) try k.d.synchronize();
            if (k.moe_batch) |*old| old.free();
            k.moe_batch = buf;
            k.moe_batch_slots = max_slots;
        }
    }

    pub fn reserveMoe(k: *Kernels, max_act_floats: usize) !void {
        if (max_act_floats > k.moe_act_floats) {
            var buf = try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_act_floats, 4));
            errdefer buf.free();
            if (k.moe_act != null) try k.d.synchronize();
            if (k.moe_act) |*old| old.free();
            k.moe_act = buf;
            k.moe_act_floats = max_act_floats;
        }
        try k.reserveMoeBatch(moe_rt.default_batch_slots);
    }

    /// Room for X ahead: gate's and up's codes [pairs][width], then their scales; none past the staged loop's width.
    pub fn reserveMoeXq(k: *Kernels, max_pairs: usize, width: usize) !void {
        if (width == 0 or width % 128 != 0) return error.InvalidTfq6Geometry;
        if (width > moe_rt.xq_max_width) return; // the former loop takes such widths and ignores X ahead
        if (max_pairs <= k.moe_xq_pairs and width <= k.moe_xq_width) return;
        const pairs = @max(max_pairs, k.moe_xq_pairs);
        const w = @max(width, k.moe_xq_width);
        const codes = try std.math.mul(usize, pairs, w);
        const scales = try std.math.mul(usize, pairs, w / 128 * 4);
        const buf = try DeviceBuffer.alloc(k.d, try std.math.mul(usize, 2, try std.math.add(usize, codes, scales)));
        if (k.moe_xq) |*old| old.free();
        k.moe_xq = buf;
        k.moe_xq_pairs = pairs;
        k.moe_xq_width = w;
    }
};
