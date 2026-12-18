const std = @import("std");

pub const max_top_k = 64;
pub const MergeOrder = enum { routing_slot, expert_id };
pub const Error = error{
    InvalidTopK,
    SlotOutOfBounds,
    IncompleteSlots,
    DuplicateSlot,
    DimMismatch,
    NonFiniteWeight,
    InvalidWeight,
    NonFiniteOutput,
    AliasedStorage,
    Overflow,
};

// A coordinator serializes calls; worker completion order is unrestricted, and no allocator is used.
pub const Merge = struct {
    top_k: usize,
    dim: usize,
    completed: u64 = 0,
    required: u64,
    storage: []f32,
    weights: [max_top_k]f32 = undefined,
    canonical_slots: [max_top_k]u8 = undefined,

    // The caller exclusively owns storage for this merge's lifetime; arriving rows are copied into it.
    pub fn init(ids: []const u32, weights: []const f32, dim: usize, storage: []f32, order: MergeOrder) Error!Merge {
        if (ids.len == 0 or ids.len > max_top_k) return error.InvalidTopK;
        if (weights.len != ids.len or dim == 0) return error.DimMismatch;
        const elements = try std.math.mul(usize, ids.len, dim);
        _ = try std.math.mul(usize, elements, @sizeOf(f32));
        if (storage.len < elements) return error.DimMismatch;
        var result: Merge = .{
            .top_k = ids.len,
            .dim = dim,
            .required = if (ids.len == max_top_k) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(ids.len)) - 1,
            .storage = storage[0..elements],
        };
        for (weights, 0..) |weight, i| {
            if (!std.math.isFinite(weight)) return error.NonFiniteWeight;
            if (weight < 0) return error.InvalidWeight;
            result.weights[i] = weight;
            result.canonical_slots[i] = @intCast(i);
        }
        if (order == .expert_id) {
            for (1..ids.len) |i| {
                const slot = result.canonical_slots[i];
                var at = i;
                while (at > 0 and ids[result.canonical_slots[at - 1]] > ids[slot]) : (at -= 1) {
                    result.canonical_slots[at] = result.canonical_slots[at - 1];
                }
                result.canonical_slots[at] = slot;
            }
        }
        return result;
    }

    pub fn submit(self: *Merge, slot: usize, row: []const f32) Error!void {
        if (slot >= self.top_k) return error.SlotOutOfBounds;
        const mask = @as(u64, 1) << @as(u6, @intCast(slot));
        if (self.completed & mask != 0) return error.DuplicateSlot;
        if (row.len != self.dim) return error.DimMismatch;
        const row_bytes = std.mem.sliceAsBytes(row);
        if (overlaps(std.mem.sliceAsBytes(self.storage), row_bytes) or
            overlaps(std.mem.asBytes(self), row_bytes)) return error.AliasedStorage;
        for (row) |value| if (!std.math.isFinite(value)) return error.NonFiniteOutput;
        const start = try std.math.mul(usize, slot, self.dim);
        const end = try std.math.add(usize, start, self.dim);
        @memcpy(self.storage[start..end], row);
        self.completed |= mask;
    }

    // Each term rounds to f32 before addition; expert-ID ties retain routing-slot order, starting from +0.
    pub fn finalize(self: *const Merge, output: []f32) Error!void {
        @setFloatMode(.strict);
        if (self.completed != self.required) return error.IncompleteSlots;
        if (output.len != self.dim) return error.DimMismatch;
        const output_bytes = std.mem.sliceAsBytes(output);
        if (overlaps(std.mem.sliceAsBytes(self.storage), output_bytes) or
            overlaps(std.mem.asBytes(self), output_bytes)) return error.AliasedStorage;
        for (output, 0..) |*value, column| {
            var sum: f32 = 0;
            for (self.canonical_slots[0..self.top_k]) |slot| {
                const start = try std.math.mul(usize, slot, self.dim);
                const index = try std.math.add(usize, start, column);
                const term: f32 = self.storage[index] * self.weights[slot];
                sum = sum + term;
            }
            value.* = sum;
        }
    }

    pub fn reset(self: *Merge) void {
        self.completed = 0;
    }
};

fn overlaps(a: []const u8, b: []const u8) bool {
    const a_start = @intFromPtr(a.ptr);
    const b_start = @intFromPtr(b.ptr);
    return if (a_start <= b_start) b_start - a_start < a.len else a_start - b_start < b.len;
}
