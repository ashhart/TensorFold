const std = @import("std");
const keys = @import("graph_key.zig");

pub const Scalar = enum { token_position, kv_write_offset, sequence_length, rng_seed, rng_counter };
pub const Width = enum { u32, u64 };
pub const max_patches = 64 * @typeInfo(Scalar).@"enum".field_names.len;

pub const Descriptor = struct {
    buffer: u8,
    offset: u64,
    slot: u6,
    scalar: Scalar,
    width: Width,
};

pub const Slot = struct {
    token_position: u64,
    kv_write_offset: u64,
    sequence_length: u64,
    rng_seed: u64,
    rng_counter: u64,

    fn get(self: Slot, scalar: Scalar) u64 {
        return switch (scalar) {
            inline else => |tag| @field(self, @tagName(tag)),
        };
    }
};

pub const Values = struct {
    slots: [64]Slot = @splat(std.mem.zeroes(Slot)),
    // The adapter restores all rejected state before taking the eager path.
    rollback: bool = false,
};

pub const Limits = struct {
    positions: u64,
    kv_rows: u64,
    sequence_length: u64,
    rng_counter: u64,
};

pub const StateBits = struct {
    logits: []const u8,
    kv: []const u8,
    tokens: []const u8,
    rng: []const u8,
    position: []const u8,
    recurrent: []const u8 = &.{},
};

pub const Patch = struct {
    buffer: u8,
    address: u64,
    generation: u64,
    offset: u64,
    width: Width,
    value: u64,
};

pub const Reason = enum { miss, warmup, key_changed, rollback, bounds, invalid_plan, busy, closed };
pub const Decision = union(enum) { eager: Reason, replay: []const Patch };

pub const Plan = struct {
    key: keys.Key,
    limits: Limits,
    count: usize,
    descriptors: [max_patches]Descriptor = undefined,
    qualified: bool = false,

    pub fn init(key: keys.Key, limits: Limits, descriptors: []const Descriptor) !Plan {
        if (descriptors.len > max_patches) return error.InvalidPlan;
        var plan: Plan = .{ .key = key, .limits = limits, .count = descriptors.len };
        @memcpy(plan.descriptors[0..descriptors.len], descriptors);
        try plan.validate();
        return plan;
    }

    pub fn validate(self: *const Plan) !void {
        try self.key.validate();
        if (self.count > max_patches or self.limits.positions == 0 or self.limits.kv_rows == 0 or
            self.limits.sequence_length == 0) return error.InvalidPlan;
        var seen: [64]u8 = @splat(0);
        for (self.descriptors[0..self.count], 0..) |d, index| {
            if (self.key.signature.active_slots & (@as(u64, 1) << d.slot) == 0 or
                d.buffer >= self.key.buffer_count) return error.InvalidPlan;
            const bytes: u64 = if (d.width == .u32) 4 else 8;
            const buffer = self.key.buffers[d.buffer];
            if (d.offset > buffer.bytes or bytes > buffer.bytes - d.offset or
                (buffer.address + d.offset) % bytes != 0) return error.InvalidPlan;
            const bit = @as(u8, 1) << @as(u3, @intCast(@backingInt(d.scalar)));
            if (seen[d.slot] & bit != 0) return error.InvalidPlan;
            seen[d.slot] |= bit;
            for (self.descriptors[0..index]) |previous| {
                const old_bytes: u64 = if (previous.width == .u32) 4 else 8;
                const old_start = self.key.buffers[previous.buffer].address + previous.offset;
                const start = buffer.address + d.offset;
                if (start < old_start + old_bytes and old_start < start + bytes) return error.AliasedPatch;
            }
        }
        for (seen, 0..) |fields, slot| {
            if (self.key.signature.active_slots & (@as(u64, 1) << @intCast(slot)) != 0 and fields != 0b11111)
                return error.MissingPatch;
        }
    }

    // The adapter supplies every observable from eager and captured executions on identical inputs and state.
    pub fn qualify(self: *Plan, eager: StateBits, captured: StateBits) !void {
        self.qualified = false;
        try self.validate();
        inline for (@typeInfo(StateBits).@"struct".field_names) |field_name| {
            const a = @field(eager, field_name);
            const b = @field(captured, field_name);
            if (comptime !std.mem.eql(u8, field_name, "recurrent")) {
                if (a.len == 0) return error.EmptyProof;
            }
            if (!std.mem.eql(u8, a, b)) return error.InexactCapture;
        }
        self.qualified = true;
    }

    pub fn prepare(self: *const Plan, current: keys.Key, values: Values, output: []Patch) Decision {
        if (!self.key.eql(current)) return .{ .eager = .key_changed };
        if (!self.qualified) return .{ .eager = .warmup };
        if (values.rollback) return .{ .eager = .rollback };
        self.validate() catch return .{ .eager = .invalid_plan };
        if (output.len < self.count) return .{ .eager = .bounds };
        const rows = @as(u64, self.key.signature.draft_horizon) + 1;
        for (values.slots, 0..) |slot, index| {
            if (self.key.signature.active_slots & (@as(u64, 1) << @intCast(index)) == 0) continue;
            if (slot.token_position >= self.limits.positions or rows > self.limits.positions - slot.token_position or
                slot.kv_write_offset > self.limits.kv_rows or rows > self.limits.kv_rows - slot.kv_write_offset or
                slot.sequence_length == 0 or slot.sequence_length > self.limits.sequence_length or
                rows - 1 > self.limits.sequence_length - slot.sequence_length or
                slot.rng_counter > self.limits.rng_counter or
                rows > self.limits.rng_counter - slot.rng_counter) return .{ .eager = .bounds };
        }
        for (self.descriptors[0..self.count]) |d| {
            if (d.width == .u32) {
                const value = values.slots[d.slot].get(d.scalar);
                const advance = switch (d.scalar) {
                    .rng_seed => 0,
                    .rng_counter => rows,
                    else => rows - 1,
                };
                if (value > std.math.maxInt(u32) or advance > std.math.maxInt(u32) - value)
                    return .{ .eager = .bounds };
            }
        }
        for (self.descriptors[0..self.count], output[0..self.count]) |d, *patch| {
            const buffer = self.key.buffers[d.buffer];
            patch.* = .{
                .buffer = d.buffer,
                .address = buffer.address,
                .generation = buffer.generation,
                .offset = d.offset,
                .width = d.width,
                .value = values.slots[d.slot].get(d.scalar),
            };
        }
        return .{ .replay = output[0..self.count] };
    }
};
