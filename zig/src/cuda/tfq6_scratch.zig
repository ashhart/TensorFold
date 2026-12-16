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
};
