//! One aggregate row frame owns activation, group sums and metadata independently of stream caches.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const Ref = @import("projection.zig").Ref;

pub const Field = enum { ids, dims, positions, hidden, residual, input, sums, mixed, mixer_out, output, z, a, b, query, key, value, norm_query, norm_key, q_gate, gate, up, activated, act_sums, logits, drawn, eps, parents, windows, row_slots, segments, keeps, kept_rows, rotated_key, takes, slot_steps, router, picks, route_weights, offsets, order, sorted_weights, sorted_rows, expert_gate, expert_up, expert_act, expert_out, expert_sums, tail_dims, h_streams, mhc_coeff, flows };

/// A prompt pass's rows at most (a chain); rounds with trees and every logits row stay within `logit_rows`.
pub const max_rows = 2048;

/// The router's output pitch: its rows (a multiple of 64, the tensor units' dense product's pitch).
fn routerRows(config: Config) usize {
    return if (config.moe()) @import("widths.zig").routerRows(config.experts) else 0;
}
pub const logit_rows = 128;

pub fn allocationSizes(config: Config, capacity: u32) [std.enums.values(Field).len]usize {
    const mp = 16 * ((capacity + 15) / 16);
    const slots: usize = if (config.moe()) capacity * (config.top_k + 1) else 0; // a row's picks and its shared expert
    const affine_moe_slots: usize = if (config.moe() and !config.exl3) slots else 0;
    return .{
        capacity * 4,                                                                       8 * 4,                                                                                                                                                       3 * capacity * 4,
        capacity * config.hidden * 2,                                                       capacity * config.hidden * 2,                                                                                                                                capacity * config.hidden * 2,
        mp * @max(config.hidden, @max(config.intermediate, config.gdnValueDim())) / 64 * 4, capacity * @max(config.hidden, @max(config.gdnQkvDim(), @max(config.qDim(), @max(2 * config.intermediate, config.gdnValueDim() + 2 * config.v_heads)))) * 2, capacity * config.gdnValueDim() * 2,
        capacity * config.hidden * 2,                                                       capacity * config.gdnValueDim() * 2,                                                                                                                         capacity * config.v_heads * 2,
        capacity * config.v_heads * 2,                                                      capacity * config.heads * config.head_dim * 2,                                                                                                               capacity * config.kvDim() * 2,
        capacity * config.kvDim() * 2,                                                      capacity * config.heads * config.head_dim * 2,                                                                                                               capacity * config.kvDim() * 2,
        capacity * config.qDim() * 2,                                                       capacity * config.intermediate * 2,                                                                                                                          capacity * config.intermediate * 2,
        capacity * config.intermediate * 2,                                                 mp * config.intermediate / 64 * 4,                                                                                                                           @min(capacity, logit_rows) * config.vocab * 2,
        capacity * 4,                                                                       4,                                                                                                                                                           capacity * 4,
        capacity * config.conv_kernel * 4,                                                  capacity * 4,                                                                                                                                                capacity * 16,
        capacity * 16,                                                                      capacity * 4,                                                                                                                                                capacity * config.kvDim() * 2,
        capacity * 4,                                                                       capacity * @sizeOf(@import("core").tree_slots.Step),
            // the routed block: a row's logits, its picks and weights, the sorted slots, the experts' rows
                                                                                                                capacity * routerRows(config) * 2,
        slots * 4,                                                                          slots * 4,                                                                                                                                                   if (affine_moe_slots > 0) (config.experts + 1) * 4 else 0,
        affine_moe_slots * 4,                                                               affine_moe_slots * 4,                                                                                                                                        affine_moe_slots * config.hidden * 2,
        affine_moe_slots * config.moe_intermediate * 2,                                     affine_moe_slots * config.moe_intermediate * 2,                                                                                                              affine_moe_slots * config.moe_intermediate * 2,
        affine_moe_slots * config.hidden * 2,                                               affine_moe_slots * @max(config.hidden, config.moe_intermediate) / 64 * 4,
        8 * 4, // the prompt tail's dims: its rows, then the whole chunk's padded rows (the group sums' stride)
        if (config.looped) capacity * 2 * config.hidden * 2 else 0,
        if (config.looped) capacity * 6 * 2 else 0,
        capacity * 4,
    };
}

pub const small_rows = 512;
const scratch_fields = [_]Field{ .hidden, .residual, .input, .sums, .mixed, .mixer_out, .output, .z, .a, .b, .query, .key, .value, .norm_query, .norm_key, .q_gate, .gate, .up, .activated, .act_sums, .h_streams, .mhc_coeff };

pub fn decodeSizes(config: Config, capacity: u32) [scratch_fields.len]usize {
    const widths = allocationSizes(config, @min(capacity, small_rows));
    var result: [scratch_fields.len]usize = undefined;
    for (scratch_fields, &result) |field, *bytes| bytes.* = widths[@backingInt(field)];
    return result;
}

/// A norm deferred into the mixer's entry quants (tf_sq_nrm stages it in place of X): the pre-norm rows,
/// the optional residual (input_norm has none — no add, no combined write), the norm weight, eps and the
/// combined-residual target. `block()` sets it for one layer; the mixer's first fused quant writes `ho`.
pub const NrmCtx = struct { h: Ref, r: ?Ref, wt: Ref, eps: Ref, ho: Ref, width: u32, rows: u32, shift: bool };

pub const Frame = struct {
    buffers: [std.enums.values(Field).len]mtl.Buffer,
    capacity: u32,
    config: Config,
    standby: ?[scratch_fields.len]mtl.Buffer = null,
    small: bool = false,
    /// The current layer's deferred input norm, where its mixer entry quants take tf_sq_nrm.
    nrm_ctx: ?NrmCtx = null,

    pub fn init(device: mtl.Device, config: Config, capacity: u32) !Frame {
        if (capacity == 0 or capacity > max_rows) return error.BadFrameRows;
        const widths = allocationSizes(config, capacity);
        comptime std.debug.assert(widths.len == std.enums.values(Field).len);
        var buffers: [widths.len]mtl.Buffer = undefined;
        var count: usize = 0;
        errdefer for (buffers[0..count]) |b| b.deinit();
        for (widths, &buffers) |bytes, *b| {
            b.* = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            count += 1;
        }
        var standby: ?[scratch_fields.len]mtl.Buffer = null;
        if (capacity > small_rows) {
            var bank: [scratch_fields.len]mtl.Buffer = undefined;
            var made: usize = 0;
            errdefer for (bank[0..made]) |buffer| buffer.deinit();
            for (decodeSizes(config, capacity), &bank) |bytes, *buffer| {
                buffer.* = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                made += 1;
            }
            standby = bank;
        }
        buffers[@backingInt(Field.eps)].slice(f32, 1)[0] = config.eps;
        return .{ .buffers = buffers, .capacity = capacity, .config = config, .standby = standby };
    }

    /// Slots a pass of `rows` makes: each row's top-k picks and its shared expert.
    pub fn slotsOf(frame: *const Frame, rows: u32) u32 {
        return rows * @as(u32, @intCast(frame.config.top_k + 1));
    }

    pub fn deinit(frame: *Frame) void {
        for (frame.buffers) |b| b.deinit();
        if (frame.standby) |bank| for (bank) |b| b.deinit();
    }

    /// Both banks keep their residency even when the next completed round changes the active views.
    pub fn appendBuffers(frame: *const Frame, a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(a, &frame.buffers);
        if (frame.standby) |bank| try list.appendSlice(a, &bank);
    }

    pub fn get(frame: *const Frame, field: Field) Ref {
        return .{ .buffer = frame.buffers[@backingInt(field)] };
    }

    /// Called between completed rounds; metadata, position planes and outputs retain their original owners.
    pub fn setRows(frame: *Frame, ids: []const u32, positions: []const i32) !void {
        if (ids.len == 0 or ids.len > frame.capacity or positions.len != ids.len) return error.BadFrameRows;
        if (frame.standby) |*bank| {
            const small = ids.len <= small_rows;
            if (small != frame.small) {
                for (scratch_fields, bank) |field, *buffer| std.mem.swap(mtl.Buffer, &frame.buffers[@backingInt(field)], buffer);
                frame.small = small;
            }
        }
        @memcpy(frame.get(.ids).buffer.slice(u32, ids.len), ids);
        @memcpy(frame.get(.positions).buffer.slice(i32, positions.len), positions);
        @memset(frame.get(.dims).buffer.slice(i32, 8), 0);
        frame.get(.dims).buffer.slice(i32, 8)[0] = @intCast(ids.len);
        frame.get(.dims).buffer.slice(i32, 8)[1] = @intCast(16 * ((ids.len + 15) / 16));
    }

    /// The prompt tail's dims for rows [from, total): its rows, then the whole chunk's padded rows as `dims` has them.
    pub fn setTail(frame: *Frame, from: u32, total: u32) void {
        const dims = frame.get(.tail_dims).buffer.slice(i32, 8);
        @memset(dims, 0);
        dims[0] = @intCast(total - from);
        dims[1] = @intCast(16 * ((total + 15) / 16));
    }
};
