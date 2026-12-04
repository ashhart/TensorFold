const std = @import("std");
const format = @import("tfq6_format.zig");

const Allocator = std.mem.Allocator;
const Meta = *align(1) const format.Tfp6TensorMeta;

pub const Geometry = struct {
    experts: u32,
    hidden: u32,
    intermediate: u32,
    shared_intermediate: ?u32 = null,
};

pub const Activation = enum { a16, a8_hadamard };

pub fn activation(meta: Meta) Activation {
    return if (meta.hasA8()) .a8_hadamard else .a16;
}

pub const Expert = struct {
    gate: Meta,
    up: Meta,
    down: Meta,
};

pub const Layer = struct {
    shard: format.Tfp6Shard,
    routed: []Expert,
    shared: ?Expert,

    pub fn deinit(self: Layer, a: Allocator) void {
        a.free(self.routed);
    }
};

fn projection(shard: format.Tfp6Shard, prefix: []const u8, suffix: []const u8, rows: u32, cols: u32) !Meta {
    var name: [56]u8 = undefined;
    const key = try std.fmt.bufPrint(&name, "{s}.{s}", .{ prefix, suffix });
    const meta = shard.find(key) orelse return error.MissingTfq6ExpertProjection;
    if (meta.origR() != rows or meta.origC() != cols) return error.InvalidTfq6Geometry;
    return meta;
}

fn expert(shard: format.Tfp6Shard, prefix: []const u8, hidden: u32, intermediate: u32) !Expert {
    return .{
        .gate = try projection(shard, prefix, "gate", intermediate, hidden),
        .up = try projection(shard, prefix, "up", intermediate, hidden),
        .down = try projection(shard, prefix, "down", hidden, intermediate),
    };
}

/// The returned projection views borrow the validated sidecar bytes.
pub fn read(a: Allocator, bytes: []const u8, geometry: Geometry) !Layer {
    return readValidated(a, try format.validateTfp6Shard(bytes), geometry);
}

fn readValidated(a: Allocator, shard: format.Tfp6Shard, geometry: Geometry) !Layer {
    if (geometry.experts == 0 or geometry.hidden == 0 or geometry.intermediate == 0) return error.InvalidTfq6Geometry;
    const expert_count = @as(u64, geometry.experts) + @intFromBool(geometry.shared_intermediate != null);
    if (shard.metas.len != expert_count * 3) return error.InvalidTfq6ExpertCount;
    const routed = try a.alloc(Expert, geometry.experts);
    errdefer a.free(routed);
    for (routed, 0..) |*view, i| {
        var name: [16]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&name, "e{d:0>3}", .{i});
        view.* = try expert(shard, prefix, geometry.hidden, geometry.intermediate);
    }
    return .{
        .shard = shard,
        .routed = routed,
        .shared = if (geometry.shared_intermediate) |width| try expert(shard, "shared", geometry.hidden, width) else null,
    };
}

const TestProjection = struct {
    name: []const u8,
    rows: u32,
    cols: u32,
    rate: u32,
    flags: u32 = 0,

    fn meta(self: TestProjection) format.Tfp6TensorMeta {
        var tensor = std.mem.zeroes(format.Tfp6TensorMeta);
        @memcpy(tensor.name[0..self.name.len], self.name);
        tensor.r = self.rows;
        tensor.c = self.cols;
        tensor.rate_x2 = self.rate;
        tensor.flags = self.flags;
        return tensor;
    }
};

test "binds routed and shared dimensions while preserving each projection's checkpoint activation" {
    const a = std.testing.allocator;
    const sources = [_]TestProjection{
        .{ .name = "e000.gate", .rows = 512, .cols = 2048, .rate = 10, .flags = format.flag_a8_hadamard },
        .{ .name = "e000.up", .rows = 512, .cols = 2048, .rate = 8 },
        .{ .name = "e000.down", .rows = 2048, .cols = 512, .rate = 9, .flags = format.flag_a8_hadamard },
        .{ .name = "shared.gate", .rows = 256, .cols = 2048, .rate = 12, .flags = format.flag_a8_hadamard },
        .{ .name = "shared.up", .rows = 256, .cols = 2048, .rate = 12, .flags = format.flag_a8_hadamard },
        .{ .name = "shared.down", .rows = 2048, .cols = 256, .rate = 12, .flags = format.flag_a8_hadamard },
    };
    var metadata: [sources.len]format.Tfp6TensorMeta = undefined;
    for (&metadata, sources) |*m, row| m.* = row.meta();
    var shard: format.Tfp6Shard = .{
        .bytes = &.{},
        .header = std.mem.zeroes(format.Tfp6Header),
        .metas = &metadata,
        .scales = &.{},
        .su_sv = &.{},
        .weights = &.{},
    };
    shard.header.flags = format.flag_a8_hadamard;
    const geometry: Geometry = .{ .experts = 1, .hidden = 2048, .intermediate = 512, .shared_intermediate = 256 };

    const layer = try readValidated(a, shard, geometry);
    defer layer.deinit(a);
    try std.testing.expectEqual(Activation.a8_hadamard, activation(layer.routed[0].gate));
    try std.testing.expectEqual(Activation.a16, activation(layer.routed[0].up));
    try std.testing.expectEqual(Activation.a8_hadamard, activation(layer.routed[0].down));
    try std.testing.expectEqual(Activation.a8_hadamard, activation(layer.shared.?.down));
    try std.testing.expectEqual(@as(u32, 8), layer.routed[0].up.rate_x2);
    try std.testing.expectEqual(@as(u32, 256), layer.shared.?.down.origC());

    metadata[1].orig_c = 2047;
    try std.testing.expectError(error.InvalidTfq6Geometry, readValidated(a, shard, geometry));
    metadata[1].orig_c = 0;
    metadata[1].name[0] = 'x';
    try std.testing.expectError(error.MissingTfq6ExpertProjection, readValidated(a, shard, geometry));
    shard.metas = metadata[0..5];
    try std.testing.expectError(error.InvalidTfq6ExpertCount, readValidated(a, shard, geometry));
}
