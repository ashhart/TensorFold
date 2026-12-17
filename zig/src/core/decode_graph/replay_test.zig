const std = @import("std");
const testing = std.testing;
const keys = @import("graph_key.zig");
const graphs = @import("graph_pool.zig");
const replay = @import("replay_plan.zig");
const f = @import("fixtures.zig");

test "decode graph replay: warmup, proof mismatch, rollback and key change" {
    const k = f.key();
    var plan = try f.plan(k);
    var output: [5]replay.Patch = undefined;
    try testing.expectEqual(replay.Reason.warmup, plan.prepare(k, f.values(0), &output).eager);
    inline for (@typeInfo(replay.StateBits).@"struct".field_names) |field_name| {
        var different = f.proof;
        @field(different, field_name) = "changed";
        try testing.expectError(error.InexactCapture, plan.qualify(f.proof, different));
        try testing.expectEqual(replay.Reason.warmup, plan.prepare(k, f.values(0), &output).eager);
    }
    var empty = f.proof;
    empty.logits = &.{};
    try testing.expectError(error.EmptyProof, plan.qualify(empty, empty));
    try plan.qualify(f.proof, f.proof);
    var changed = k;
    changed.signature.draft_horizon = 1;
    try testing.expectEqual(replay.Reason.key_changed, plan.prepare(changed, f.values(0), &output).eager);
    var values = f.values(0);
    values.rollback = true;
    try testing.expectEqual(replay.Reason.rollback, plan.prepare(k, values, &output).eager);
    try testing.expectEqual(@as(usize, 5), plan.prepare(k, f.values(0), &output).replay.len);
}

test "decode graph replay: descriptors reject missing, overlapping and out of range patches" {
    const k = f.key();
    const original = try f.plan(k);
    var plan = original;
    plan.count -= 1;
    try testing.expectError(error.MissingPatch, plan.validate());
    plan = original;
    plan.descriptors[1].offset = plan.descriptors[0].offset;
    try testing.expectError(error.AliasedPatch, plan.validate());
    plan = original;
    plan.descriptors[1].scalar = plan.descriptors[0].scalar;
    try testing.expectError(error.InvalidPlan, plan.validate());
    plan = original;
    plan.descriptors[0].offset = 4096;
    try testing.expectError(error.InvalidPlan, plan.validate());
    plan.descriptors[0].offset = std.math.maxInt(u64);
    try testing.expectError(error.InvalidPlan, plan.validate());
    plan = original;
    plan.descriptors[0].offset = 1;
    try testing.expectError(error.InvalidPlan, plan.validate());
    plan = original;
    plan.descriptors[0].buffer = k.buffer_count;
    try testing.expectError(error.InvalidPlan, plan.validate());
    plan = original;
    plan.descriptors[0].slot = 1;
    try testing.expectError(error.InvalidPlan, plan.validate());
    plan = original;
    plan.key.buffers[1] = plan.key.buffers[0];
    plan.descriptors[1].buffer = 1;
    plan.descriptors[1].offset = 0;
    try testing.expectError(error.AliasedPatch, plan.validate());
    plan = original;
    plan.count = replay.max_patches + 1;
    try testing.expectError(error.InvalidPlan, plan.validate());
}

test "decode graph replay: all bounds fail before any patch is published" {
    var k = f.key();
    k.signature.draft_horizon = 3;
    var plan = try f.plan(k);
    try plan.qualify(f.proof, f.proof);
    const sentinel: replay.Patch = .{ .buffer = 7, .address = 8, .generation = 9, .offset = 10, .width = .u32, .value = 11 };
    var output: [5]replay.Patch = @splat(sentinel);
    inline for (.{ "token_position", "kv_write_offset", "sequence_length", "rng_counter" }) |field_name| {
        var values = f.values(0);
        @field(values.slots[0], field_name) = std.math.maxInt(u64);
        try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, values, &output).eager);
        for (output) |patch| try testing.expectEqualDeep(sentinel, patch);
    }
    var values = f.values(0);
    values.slots[0].sequence_length = 0;
    try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, values, &output).eager);
    try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, f.values(125), &output).eager);
    try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, f.values(0), output[0..4]).eager);
    plan.descriptors[4].width = .u32;
    values = f.values(0);
    values.slots[0].rng_counter = @as(u64, std.math.maxInt(u32)) + 1;
    try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, values, &output).eager);
    values.slots[0].rng_counter = std.math.maxInt(u32) - 1;
    try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, values, &output).eager);
    for (output) |patch| try testing.expectEqualDeep(sentinel, patch);
    plan.descriptors[4].width = .u64;
    try testing.expectEqual(@as(usize, 5), plan.prepare(k, f.values(124), &output).replay.len);
    plan.descriptors[0].offset = 3;
    try testing.expectEqual(replay.Reason.invalid_plan, plan.prepare(k, f.values(0), &output).eager);
}

test "decode graph replay: dense RNG counter cannot overflow on commit" {
    const k = f.key();
    var plan = try f.plan(k);
    try plan.qualify(f.proof, f.proof);
    var output: [5]replay.Patch = undefined;
    var values = f.values(0);
    values.slots[0].rng_counter = std.math.maxInt(u64);
    try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, values, &output).eager);
    values.slots[0].rng_counter -= 1;
    try testing.expectEqual(@as(usize, 5), plan.prepare(k, values, &output).replay.len);
}

test "decode graph replay: 32 bit scalars bound every speculative row" {
    var k = f.key();
    k.signature.draft_horizon = 1;
    inline for (@typeInfo(replay.Scalar).@"enum".field_names, 0..) |field_name, index| {
        const scalar = @field(replay.Scalar, field_name);
        var plan = try f.plan(k);
        plan.limits = .{ .positions = std.math.maxInt(u64), .kv_rows = std.math.maxInt(u64), .sequence_length = std.math.maxInt(u64), .rng_counter = std.math.maxInt(u64) };
        plan.descriptors[index].width = .u32;
        try plan.qualify(f.proof, f.proof);
        var values = f.values(0);
        @field(values.slots[0], field_name) = std.math.maxInt(u32);
        var output: [5]replay.Patch = undefined;
        if (scalar == .rng_seed) {
            try testing.expectEqual(@as(usize, 5), plan.prepare(k, values, &output).replay.len);
        } else {
            try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, values, &output).eager);
            @field(values.slots[0], field_name) -= if (scalar == .rng_counter) 2 else 1;
            try testing.expectEqual(@as(usize, 5), plan.prepare(k, values, &output).replay.len);
        }
    }
}

test "decode graph replay: all 64 active slots and maximum patch list" {
    var k = f.key();
    k.signature.active_slots = std.math.maxInt(u64);
    k.signature.batch_size = 64;
    var plan = try f.plan(k);
    try plan.qualify(f.proof, f.proof);
    var output: [replay.max_patches]replay.Patch = undefined;
    var values = f.values(0);
    values.slots[63].rng_seed = 0xdeadbeef;
    const patches = plan.prepare(k, values, &output).replay;
    try testing.expectEqual(@as(usize, 320), patches.len);
    try testing.expectEqual(@as(u64, 0xdeadbeef), patches[318].value);
    values.slots[63].kv_write_offset = 128;
    try testing.expectEqual(replay.Reason.bounds, plan.prepare(k, values, &output).eager);
    k.signature.active_slots = @as(u64, 1) << 63;
    k.signature.batch_size = 1;
    plan = try f.plan(k);
    try plan.qualify(f.proof, f.proof);
    try testing.expectEqual(@as(usize, 5), plan.prepare(k, f.values(0), &output).replay.len);
}

test "decode graph replay: hot hit patch pin submit and completion allocate nothing" {
    var allocator = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 3, .resize_fail_index = 0 });
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(allocator.allocator(), 2, 4, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    const k = f.key();
    try pool.install(try f.plan(k), 1);
    try f.qualify(&pool, k);
    var output: [5]replay.Patch = undefined;
    for (1..65) |step| {
        const hit = pool.prepare(k, f.values(step - 1), &output).replay;
        try pool.submit(hit.lease, pool.makeFence(step));
        try pool.complete(pool.makeFence(step));
    }
    try testing.expectEqual(@as(usize, 3), allocator.alloc_index);
    try testing.expect(!allocator.has_induced_failure);
}

const State = struct {
    kv: [128]u32 = @splat(0),
    tokens: [128]u32 = @splat(0),
    logits: [4]u32 = @splat(0),
    recurrent: u32 = 17,
    counter: u64 = 0,
    position: usize = 0,
};

fn sample(logits: [4]u32, seed: u64, counter: u64, mode: keys.Sampling) u32 {
    if (mode == .keyed) return @truncate((seed +% counter) ^ logits[0]);
    var best: usize = 0;
    for (1..4) |i| if (@as(f32, @bitCast(logits[i])) > @as(f32, @bitCast(logits[best]))) {
        best = i;
    };
    return @intCast(best);
}

// Serial arithmetic oracle: rows, layers, then output columns in the eager operation order.
fn eagerStep(state: *State, slot: replay.Slot, mode: keys.Sampling, layers: u32) void {
    const position: usize = @intCast(slot.token_position);
    const previous = if (position == 0) 0 else state.kv[position - 1];
    var x = @as(f32, @floatFromInt((previous ^ state.recurrent) % 997)) / 1024.0;
    for (0..layers) |layer| {
        x = x * 0.875;
        x = x + @as(f32, @floatFromInt(layer + position + slot.sequence_length)) / 4096.0;
    }
    for (&state.logits, 0..) |*logit_bits, column| logit_bits.* = @bitCast(x + @as(f32, @floatFromInt(column)) / 16.0);
    state.kv[@intCast(slot.kv_write_offset)] = @bitCast(x);
    const token = sample(state.logits, slot.rng_seed, slot.rng_counter, mode);
    state.tokens[position] = token;
    state.recurrent +%= token;
    state.counter = slot.rng_counter + 1;
    state.position = position + 1;
}

// The fake device decodes the patch ABI and executes a captured full-step command sequence.
fn graphRows(state: *State, patches: []const replay.Patch, k: keys.Key, snapshots: *[4]State) !void {
    var scalars: [5]u64 = @splat(0);
    for (patches, 0..) |patch, i| {
        try testing.expectEqual(k.buffers[0].address, patch.address);
        try testing.expectEqual(k.buffers[0].generation, patch.generation);
        try testing.expectEqual(@as(u64, i * 8), patch.offset);
        scalars[i] = patch.value;
    }
    for (0..@as(usize, k.signature.draft_horizon) + 1) |row| {
        const position: usize = @intCast(scalars[0] + row);
        const previous = if (position == 0) 0 else state.kv[position - 1];
        var x = @as(f32, @floatFromInt((previous ^ state.recurrent) % 997)) / 1024.0;
        var layer: u32 = 0;
        while (layer < k.signature.layers) : (layer += 1) {
            x = x * 0.875;
            x = x + @as(f32, @floatFromInt(layer + position + scalars[2] + row)) / 4096.0;
        }
        var logits: [4]u32 = undefined;
        for (0..4) |column| logits[column] = @bitCast(x + @as(f32, @floatFromInt(column)) / 16.0);
        const token = sample(logits, scalars[3], scalars[4] + row, k.signature.sampling);
        state.kv[@intCast(scalars[1] + row)] = @bitCast(x);
        state.tokens[position] = token;
        state.logits = logits;
        state.recurrent +%= token;
        state.counter = scalars[4] + row + 1;
        state.position = position + 1;
        snapshots[row] = state.*;
    }
}

fn bits(state: *const State) replay.StateBits {
    return .{
        .logits = std.mem.asBytes(&state.logits),
        .kv = std.mem.asBytes(&state.kv),
        .tokens = std.mem.asBytes(&state.tokens),
        .rng = std.mem.asBytes(&state.counter),
        .position = std.mem.asBytes(&state.position),
        .recurrent = std.mem.asBytes(&state.recurrent),
    };
}

fn simulate(length: usize, backend: keys.Backend, horizon: u32, mode: keys.Sampling) !void {
    var k = f.key();
    k.signature.backend = backend;
    k.signature.draft_horizon = horizon;
    k.signature.sampling = mode;
    k.signature.layers = if (length % 2 == 0) 80 else 40;
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 1, 1, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    const plan = try f.plan(k);
    try pool.install(plan, 1);
    var output: [5]replay.Patch = undefined;
    try testing.expectEqual(replay.Reason.warmup, pool.prepare(k, f.values(0), &output).eager);
    var warm_eager: State = .{};
    var warm_graph: State = .{};
    var snapshots: [4]State = undefined;
    for (0..@as(usize, horizon) + 1) |row| eagerStep(&warm_eager, f.values(row).slots[0], mode, k.signature.layers);
    for (plan.descriptors[0..5], 0..) |d, i| output[i] = .{ .buffer = d.buffer, .address = k.buffers[0].address, .generation = k.buffers[0].generation, .offset = d.offset, .width = d.width, .value = switch (d.scalar) {
        .token_position, .kv_write_offset, .rng_counter => 0,
        .sequence_length => 1,
        .rng_seed => 0x1234,
    } };
    try graphRows(&warm_graph, &output, k, &snapshots);
    if (length == 1) {
        warm_graph.logits[0] ^= 1;
        try testing.expectError(error.InexactCapture, pool.qualify(k, bits(&warm_eager), bits(&warm_graph)));
        try testing.expectEqual(replay.Reason.warmup, pool.prepare(k, f.values(0), &output).eager);
        warm_graph.logits[0] ^= 1;
    }
    try pool.qualify(k, bits(&warm_eager), bits(&warm_graph));
    var eager: State = .{};
    var graph: State = .{};
    var fence: u64 = 0;
    var rounds: usize = 0;
    var rollback = false;
    while (eager.position < length) : (rounds += 1) {
        var values = f.values(eager.position);
        values.rollback = rollback;
        rollback = false;
        switch (pool.prepare(k, values, &output)) {
            .eager => |reason| {
                try testing.expectEqual(replay.Reason.rollback, reason);
                eagerStep(&graph, values.slots[0], mode, k.signature.layers);
                eagerStep(&eager, values.slots[0], mode, k.signature.layers);
            },
            .replay => |hit| {
                const before = graph;
                fence += 1;
                try pool.submit(hit.lease, pool.makeFence(fence));
                try graphRows(&graph, hit.patches, k, &snapshots);
                try pool.complete(pool.makeFence(fence));
                const rows = @as(usize, horizon) + 1;
                const accepted = @min(length - eager.position, if (horizon == 0) 1 else rounds % (rows + 1));
                for (0..accepted) |_| eagerStep(&eager, f.values(eager.position).slots[0], mode, k.signature.layers);
                if (accepted < rows) {
                    graph = if (accepted == 0) before else snapshots[accepted - 1];
                    rollback = true;
                }
            },
        }
        try testing.expectEqualDeep(eager, graph);
    }
}

test "decode graph replay: bit exact eager parity for 1 to 64 steps and partial acceptance rollback" {
    for (1..65) |length| {
        for (std.meta.tags(keys.Backend)) |backend| {
            for ([_]u32{ 0, 1, 3 }) |horizon| {
                for (std.meta.tags(keys.Sampling)) |mode| try simulate(length, backend, horizon, mode);
            }
        }
    }
}

test "decode graph replay: position-only mismatch rejects qualification" {
    const k = f.key();
    var plan = try f.plan(k);
    var eager: State = .{};
    eagerStep(&eager, f.values(0).slots[0], k.signature.sampling, k.signature.layers);
    var captured = eager;
    try plan.qualify(bits(&eager), bits(&captured));
    captured.position += 1;
    try testing.expectError(error.InexactCapture, plan.qualify(bits(&eager), bits(&captured)));
    var output: [5]replay.Patch = undefined;
    try testing.expectEqual(replay.Reason.warmup, plan.prepare(k, f.values(0), &output).eager);
}
