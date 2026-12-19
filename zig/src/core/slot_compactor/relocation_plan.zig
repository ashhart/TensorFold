const std = @import("std");
const SlotTable = @import("compactor.zig").SlotTable;
const types = @import("types.zig");

pub const RelocationMode = enum {
    dense_order_preserving,
    decode_first_dense,
};

pub const SlotSwap = struct {
    request_a: u64,
    slot_a: types.SlotId,
    request_b: u64,
    slot_b: types.SlotId,
};

pub const RelocationOp = union(enum) {
    move: types.SlotMove,
    swap: SlotSwap,
};

pub const BatchRelocationPlan = struct {
    allocator: std.mem.Allocator,
    mode: RelocationMode,
    max_slots: u16,
    active_count: u16,
    decode_count: u16,
    move_count: u16,
    swap_count: u16,
    ops: []RelocationOp,

    pub fn deinit(self: *BatchRelocationPlan) void {
        self.allocator.free(self.ops);
        self.* = undefined;
    }
};

// Decomposes a target slot bijection into minimal in-place moves and cycle swaps without table copies.
pub fn planBatchRelocation(
    allocator: std.mem.Allocator,
    table: *const SlotTable,
    mode: RelocationMode,
) !BatchRelocationPlan {
    if (table.slots.len == 0 or table.slots.len > 256) return error.InvalidSlotCount;
    if (table.slots.len != table.policy.max_slots) return error.InvalidSlotCount;
    var active: [256]types.Slot = undefined;
    var count: u16 = 0;
    var decodes: u16 = 0;
    var occupied: [256]bool = @splat(false);
    var cur_req: [256]u64 = @splat(0);
    var cur_dst: [256]u16 = @splat(0);
    for (table.slots, 0..) |entry, idx| {
        const slot = entry orelse continue;
        if (slot.slot_id != idx) return error.SlotIndexMismatch;
        for (active[0..count]) |seen| {
            if (seen.request_id == slot.request_id) return error.DuplicateRequest;
        }
        active[count] = slot;
        count = try std.math.add(u16, count, 1);
        if (slot.phase == .decode) decodes = try std.math.add(u16, decodes, 1);
        occupied[idx] = true;
        cur_req[idx] = slot.request_id;
    }
    if (count != table.active_count) return error.InvalidSlotCount;
    if (decodes != table.decode_count) return error.InvalidDecodeCount;
    if (mode == .decode_first_dense) {
        std.mem.sort(types.Slot, active[0..count], {}, decodeFirstLess);
    }
    for (active[0..count], 0..) |slot, dst| cur_dst[slot.slot_id] = @intCast(dst);
    var ops_buf: [256]RelocationOp = undefined;
    var op_len: u16 = 0;
    var move_count: u16 = 0;
    var swap_count: u16 = 0;
    var progressed = true;
    while (progressed) {
        progressed = false;
        for (0..table.slots.len) |src| {
            if (!occupied[src] or cur_dst[src] == src) continue;
            const dst = cur_dst[src];
            if (occupied[dst]) continue;
            ops_buf[op_len] = .{ .move = .{
                .request_id = cur_req[src],
                .from = @intCast(src),
                .to = dst,
            } };
            op_len = try std.math.add(u16, op_len, 1);
            move_count = try std.math.add(u16, move_count, 1);
            occupied[dst] = true;
            cur_req[dst] = cur_req[src];
            cur_dst[dst] = dst;
            occupied[src] = false;
            cur_req[src] = 0;
            cur_dst[src] = 0;
            progressed = true;
        }
    }
    for (0..table.slots.len) |a| {
        while (occupied[a] and cur_dst[a] != a) {
            const b = cur_dst[a];
            if (!occupied[b] or b == a) return error.RelocationCycleFailed;
            const req_a = cur_req[a];
            const req_b = cur_req[b];
            const dst_b = cur_dst[b];
            ops_buf[op_len] = .{ .swap = .{
                .request_a = req_a,
                .slot_a = @intCast(a),
                .request_b = req_b,
                .slot_b = b,
            } };
            op_len = try std.math.add(u16, op_len, 1);
            swap_count = try std.math.add(u16, swap_count, 1);
            cur_req[b] = req_a;
            cur_dst[b] = b;
            cur_req[a] = req_b;
            cur_dst[a] = dst_b;
        }
    }
    for (0..table.slots.len) |i| {
        if (occupied[i] and cur_dst[i] != i) return error.RelocationCycleFailed;
    }
    const ops = try allocator.alloc(RelocationOp, op_len);
    @memcpy(ops, ops_buf[0..op_len]);
    return .{
        .allocator = allocator,
        .mode = mode,
        .max_slots = @intCast(table.slots.len),
        .active_count = count,
        .decode_count = decodes,
        .move_count = move_count,
        .swap_count = swap_count,
        .ops = ops,
    };
}

pub fn invertOp(op: RelocationOp) RelocationOp {
    return switch (op) {
        .move => |m| .{ .move = .{ .request_id = m.request_id, .from = m.to, .to = m.from } },
        .swap => |s| .{ .swap = .{
            .request_a = s.request_b,
            .slot_a = s.slot_a,
            .request_b = s.request_a,
            .slot_b = s.slot_b,
        } },
    };
}

pub fn applyToTable(plan: *const BatchRelocationPlan, table: *SlotTable) !void {
    const Noop = struct {
        fn onOp(_: void, _: RelocationOp) !void {}
        fn onUndo(_: void, _: RelocationOp) void {}
    };
    return applyWithRollback(plan, table, {}, Noop.onOp, Noop.onUndo);
}

// Preflights every op and counter before execution and rolls back in exact reverse order on hook failure.
pub fn applyWithRollback(
    plan: *const BatchRelocationPlan,
    table: *SlotTable,
    ctx: anytype,
    comptime on_op: fn (@TypeOf(ctx), RelocationOp) anyerror!void,
    comptime on_undo: fn (@TypeOf(ctx), RelocationOp) void,
) !void {
    if (table.slots.len != plan.max_slots) return error.InvalidSlotCount;
    if (table.active_count != plan.active_count) return error.InvalidSlotCount;
    if (table.decode_count != plan.decode_count) return error.InvalidDecodeCount;
    var sim: [256]?types.Slot = @splat(null);
    @memcpy(sim[0..table.slots.len], table.slots);
    for (plan.ops) |op| try applyOpChecked(sim[0..table.slots.len], op);
    var counters = table.counters;
    if (plan.ops.len != 0) {
        counters.compactions = try std.math.add(u64, counters.compactions, 1);
        counters.moved_slots = try std.math.add(u64, counters.moved_slots, plan.ops.len);
    }
    var applied: usize = 0;
    errdefer {
        var rev = applied;
        while (rev != 0) {
            rev -= 1;
            const inv = invertOp(plan.ops[rev]);
            applyOpChecked(table.slots, inv) catch unreachable;
            on_undo(ctx, inv);
        }
    }
    for (plan.ops) |op| {
        try on_op(ctx, op);
        applyOpChecked(table.slots, op) catch unreachable;
        applied += 1;
    }
    table.counters = counters;
}

pub fn verifyDenseMoves(
    before: []const ?types.Slot,
    after: []const ?types.Slot,
    moves: []const types.SlotMove,
) !void {
    if (before.len != after.len or before.len > 256) return error.InvalidSlotCount;
    var seen_from: [256]bool = @splat(false);
    var seen_to: [256]bool = @splat(false);
    var ops: [256]RelocationOp = undefined;
    if (moves.len > 256) return error.InvalidSlotCount;
    for (moves, 0..) |m, i| {
        if (m.from >= before.len or m.to >= before.len) return error.InvalidSlotIndex;
        if (m.from == m.to) return error.NoOpMove;
        if (seen_from[m.from] or seen_to[m.to]) return error.SlotAliasing;
        if (seen_to[m.from]) return error.WriteBeforeReadHazard;
        for (moves[0..i]) |prev| {
            if (prev.request_id == m.request_id) return error.DuplicateRequest;
        }
        seen_from[m.from] = true;
        seen_to[m.to] = true;
        ops[i] = .{ .move = m };
    }
    try verifyRelocationBijection(before, after, ops[0..moves.len], true, false);
}

pub fn verifyRelocationBijection(
    before: []const ?types.Slot,
    after: []const ?types.Slot,
    ops: []const RelocationOp,
    require_dense: bool,
    require_decode_first: bool,
) !void {
    if (before.len != after.len or before.len > 256) return error.InvalidSlotCount;
    var sim: [256]?types.Slot = @splat(null);
    @memcpy(sim[0..before.len], before);
    for (ops) |op| try applyOpChecked(sim[0..before.len], op);
    var seen_ids: [256]u64 = undefined;
    var active: usize = 0;
    var saw_null = false;
    var saw_prefill = false;
    for (sim[0..before.len], after, 0..) |expected, actual, idx| {
        if (!slotsEqual(expected, actual)) return error.MetadataMismatch;
        if (actual) |slot| {
            if (slot.slot_id != idx) return error.SlotIndexMismatch;
            if (require_dense and saw_null) return error.NotDense;
            if (require_decode_first) {
                if (slot.phase == .prefill) {
                    saw_prefill = true;
                } else if (saw_prefill) return error.DecodeNotContiguous;
            }
            for (seen_ids[0..active]) |seen| {
                if (seen == slot.request_id) return error.SlotAliasing;
            }
            seen_ids[active] = slot.request_id;
            active += 1;
        } else {
            saw_null = true;
        }
    }
}

fn applyOpChecked(slots: []?types.Slot, op: RelocationOp) !void {
    switch (op) {
        .move => |m| {
            if (m.from >= slots.len or m.to >= slots.len) return error.InvalidSlotIndex;
            if (m.from == m.to) return error.NoOpMove;
            var slot = slots[m.from] orelse return error.EmptySourceSlot;
            if (slot.slot_id != m.from or slot.request_id != m.request_id) return error.SlotMismatch;
            if (slots[m.to] != null) return error.SlotAliasing;
            slot.slot_id = m.to;
            slots[m.to] = slot;
            slots[m.from] = null;
        },
        .swap => |s| {
            if (s.slot_a >= slots.len or s.slot_b >= slots.len) return error.InvalidSlotIndex;
            if (s.slot_a == s.slot_b) return error.NoOpMove;
            var a = slots[s.slot_a] orelse return error.EmptySourceSlot;
            var b = slots[s.slot_b] orelse return error.EmptySourceSlot;
            if (a.slot_id != s.slot_a or a.request_id != s.request_a) return error.SlotMismatch;
            if (b.slot_id != s.slot_b or b.request_id != s.request_b) return error.SlotMismatch;
            a.slot_id = s.slot_b;
            b.slot_id = s.slot_a;
            slots[s.slot_a] = b;
            slots[s.slot_b] = a;
        },
    }
}

fn slotsEqual(a: ?types.Slot, b: ?types.Slot) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.meta.eql(a.?, b.?);
}

fn decodeFirstLess(_: void, a: types.Slot, b: types.Slot) bool {
    if (a.phase != b.phase) return a.phase == .decode;
    if (a.priority_rank != b.priority_rank) return a.priority_rank < b.priority_rank;
    if (a.admitted_tick != b.admitted_tick) return a.admitted_tick < b.admitted_tick;
    return a.request_id < b.request_id;
}
