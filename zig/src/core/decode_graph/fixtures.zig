const std = @import("std");
const keys = @import("graph_key.zig");
const replay = @import("replay_plan.zig");
const pool = @import("graph_pool.zig");

pub fn key() keys.Key {
    return keys.Key.init(.{
        .backend = .cuda_graph,
        .batch_size = 1,
        .active_slots = 1,
        .kv_table_generation = 1,
        .rope_bucket = 128,
        .attention_bucket = 128,
        .draft_horizon = 0,
        .sampling = .keyed,
        .buffer_generation = 1,
        .layers = 80,
        .hidden_size = 1024,
        .query_heads = 8,
        .kv_heads = 1,
        .head_dim = 128,
        .execution_signature = 0x123456789abcdef,
    }, &.{
        .{ .address = 0x10000, .bytes = 4096, .generation = 1 },
        .{ .address = 0x20000, .bytes = 8192, .generation = 2 },
    }) catch unreachable;
}

pub fn plan(k: keys.Key) !replay.Plan {
    var descriptors: [replay.max_patches]replay.Descriptor = undefined;
    var count: usize = 0;
    for (0..64) |slot| {
        if (k.signature.active_slots & (@as(u64, 1) << @intCast(slot)) == 0) continue;
        inline for (std.meta.tags(replay.Scalar)) |scalar| {
            descriptors[count] = .{ .buffer = 0, .offset = count * 8, .slot = @intCast(slot), .scalar = scalar, .width = .u64 };
            count += 1;
        }
    }
    return replay.Plan.init(k, .{ .positions = 128, .kv_rows = 128, .sequence_length = 128, .rng_counter = std.math.maxInt(u64) }, descriptors[0..count]);
}

pub fn values(position: u64) replay.Values {
    return .{ .slots = @splat(.{ .token_position = position, .kv_write_offset = position, .sequence_length = position + 1, .rng_seed = 0x1234, .rng_counter = position }) };
}

pub const proof: replay.StateBits = .{ .logits = "logit-bits", .kv = "kv-bits", .tokens = "token-bits", .rng = "rng-bits", .position = "position-bits", .recurrent = "state-bits" };

pub fn qualify(p: *pool.Pool, k: keys.Key) !void {
    try p.qualify(k, proof, proof);
}

pub const Ledger = struct {
    handles: [256]usize = @splat(0),
    count: usize = 0,

    pub fn destroy(context: *anyopaque, handle: usize) void {
        const self: *Ledger = @ptrCast(@alignCast(context));
        std.debug.assert(self.count < self.handles.len);
        self.handles[self.count] = handle;
        self.count += 1;
    }
};
