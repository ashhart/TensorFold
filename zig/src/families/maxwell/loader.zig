//! Load explicitly named component tensors; official names and layer composition remain checkpoint-specific.
const std = @import("std");
const core = @import("core");
const Components = @import("config.zig").Components;
const Tensor = core.checkpoint_host.Tensor;

pub const Role = enum {
    query,
    key,
    value,
    attention_output,
    router,
    router_bias,
    expert_gate,
    expert_up,
    expert_down,
    attention_mhc_fn,
    attention_mhc_base,
    attention_mhc_scale,
    moe_mhc_fn,
    moe_mhc_base,
    moe_mhc_scale,
};

pub const role_count = std.enums.values(Role).len;
pub const Binding = struct { role: Role, name: []const u8 };
pub const Shape = struct {
    dims: [3]usize = @splat(0),
    rank: usize,

    pub fn slice(self: *const Shape) []const usize {
        return self.dims[0..self.rank];
    }
};

pub fn shape(c: Components, role: Role) !Shape {
    try c.validate();
    const wide = c.streams * c.hidden;
    const mixes = c.streams * (c.streams + 2);
    return switch (role) {
        .query, .key, .value, .attention_output => .{ .dims = .{ c.hidden, c.hidden, 0 }, .rank = 2 },
        .router => .{ .dims = .{ c.experts, c.hidden, 0 }, .rank = 2 },
        .router_bias => .{ .dims = .{ c.experts, 0, 0 }, .rank = 1 },
        .expert_gate, .expert_up => .{ .dims = .{ c.experts, c.expert_width, c.hidden }, .rank = 3 },
        .expert_down => .{ .dims = .{ c.experts, c.hidden, c.expert_width }, .rank = 3 },
        .attention_mhc_fn, .moe_mhc_fn => .{ .dims = .{ mixes, wide, 0 }, .rank = 2 },
        .attention_mhc_base, .moe_mhc_base => .{ .dims = .{ mixes, 0, 0 }, .rank = 1 },
        .attention_mhc_scale, .moe_mhc_scale => .{ .dims = .{ 3, 0, 0 }, .rank = 1 },
    };
}

pub fn dtype(role: Role) core.checkpoint_host.DType {
    return switch (role) {
        .query, .key, .value, .attention_output, .expert_gate, .expert_up, .expert_down => .bf16,
        else => .f32,
    };
}

pub fn read(ck: *core.Checkpoint, c: Components, bindings: []const Binding, out: []Tensor) !void {
    try c.validate();
    if (bindings.len != role_count or out.len != role_count) return error.IncompleteMaxwellBindings;
    var seen: [role_count]bool = @splat(false);
    for (bindings, 0..) |binding, i| {
        const role = @backingInt(binding.role);
        if (seen[role] or binding.name.len == 0) return error.DuplicateMaxwellBinding;
        for (bindings[0..i]) |previous| {
            if (std.mem.eql(u8, previous.name, binding.name)) return error.DuplicateMaxwellBinding;
        }
        seen[role] = true;
    }
    for (bindings) |binding| {
        const dims = try shape(c, binding.role);
        out[@backingInt(binding.role)] = try ck.expect(binding.name, dtype(binding.role), dims.slice());
    }
}
