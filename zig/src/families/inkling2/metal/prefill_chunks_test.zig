//! Delayed queue reads catch overwritten chunk metadata, lost early faults and premature teardown.
const std = @import("std");
const c = @import("prefill_chunks.zig");
const t = std.testing;
const names = .{ "ids", "pos", "seg_of", "segs", "conv_segs", "conv_dyn_segs" };
const Scratch = struct { ids: M.Buffer, pos: M.Buffer, seg_of: M.Buffer, segs: M.Buffer, conv_segs: M.Buffer, conv_dyn_segs: M.Buffer, gpu: usize = 123 };
const B = c.Batch(M, Scratch);
const M = struct {
    pub const ResourceOptions = struct {
        pub const shared = 0;
    };
    const Storage = struct { value: usize = 0, bytes: usize, freed: bool = false };
    const Job = struct { inputs: [6]*Storage, value: usize, completed: bool = false, bad: bool, releases: usize = 0 };
    const State = struct {
        buffers: std.ArrayList(*Storage) = .empty,
        jobs: [256]Job = undefined,
        n: usize = 0,
        waits: usize = 0,
        allocations: usize = 0,
        fail_alloc: usize = 0,
        heads: usize = 0,
        sum: usize = 0,
        fn complete(s: *State, last: usize) void {
            for (s.jobs[0 .. last + 1]) |*j| {
                if (j.completed) continue;
                for (j.inputs, 0..) |p, i| {
                    std.debug.assert(!p.freed);
                    j.bad = j.bad or p.value != j.value + i;
                }
                s.sum += j.inputs[0].value;
                j.completed = true;
            }
        }
        fn deinit(s: *State) void {
            for (s.buffers.items) |p| {
                std.debug.assert(p.freed);
                t.allocator.destroy(p);
            }
            s.buffers.deinit(t.allocator);
        }
    };
    pub const Buffer = struct {
        state: *State,
        p: *Storage,
        pub fn length(b: Buffer) usize {
            return b.p.bytes;
        }
        pub fn deinit(b: Buffer) void {
            std.debug.assert(!b.p.freed);
            for (b.state.jobs[0..b.state.n]) |j| if (!j.completed) {
                for (j.inputs) |p| std.debug.assert(p != b.p);
            };
            b.p.freed = true;
        }
    };
    pub const Device = struct {
        state: *State,
        pub fn buffer(d: Device, bytes: usize, _: usize) !Buffer {
            d.state.allocations += 1;
            if (d.state.allocations == d.state.fail_alloc) return error.OutOfMemory;
            const p = try t.allocator.create(Storage);
            errdefer t.allocator.destroy(p);
            p.* = .{ .bytes = bytes };
            try d.state.buffers.append(t.allocator, p);
            return .{ .state = d.state, .p = p };
        }
    };
    pub const CommandBuffer = struct {
        state: *State,
        index: usize,
        pub fn wait(cb: CommandBuffer) void {
            cb.state.waits += 1;
            cb.state.complete(cb.index);
        }
        pub fn status(cb: CommandBuffer) enum { committed, completed, @"error" } {
            const j = cb.state.jobs[cb.index];
            return if (!j.completed) .committed else if (j.bad) .@"error" else .completed;
        }
        pub fn failure(cb: CommandBuffer) ?[*:0]const u8 {
            std.debug.assert(cb.state.jobs[cb.index].completed);
            return if (cb.state.jobs[cb.index].bad) "injected or overwritten input" else null;
        }
        pub fn retain(cb: CommandBuffer) CommandBuffer {
            return cb;
        }
        pub fn release(cb: CommandBuffer) void {
            cb.state.jobs[cb.index].releases += 1;
            std.debug.assert(cb.state.jobs[cb.index].releases == 1);
        }
    };
};
fn source(d: M.Device, bytes: usize) !Scratch {
    var s: Scratch = undefined;
    inline for (names) |name| @field(s, name) = try d.buffer(bytes, 0);
    s.gpu = 123;
    return s;
}
fn free(s: Scratch) void {
    inline for (names) |name| @field(s, name).deinit();
}
fn enqueue(b: *B, d: M.Device, s: *const Scratch, value: usize, last: bool, bad: bool) !void {
    const entry = try b.prepare(d, s);
    try t.expectEqual(s.gpu, entry.scratch.gpu);
    var inputs: [6]*M.Storage = undefined;
    inline for (names, 0..) |name, i| {
        inputs[i] = @field(entry.scratch, name).p;
        try t.expect(inputs[i] != @field(s, name).p);
        inputs[i].value = value + i;
    }
    const state = d.state;
    const index = state.n;
    state.jobs[index] = .{ .inputs = inputs, .value = value, .bad = bad };
    state.n += 1;
    state.heads += @intFromBool(c.needsLogits(last, false, false));
    try entry.pieces.append(.{ .state = state, .index = index });
    b.submitted(entry);
}
test "Inkling prompt chunks: sixteen queued chunks keep immutable inputs and need one head and one final wait" {
    for ([_]usize{ 1, 2, 16, 17, 64, 128 }) |count| {
        var state: M.State = .{};
        defer state.deinit();
        const d: M.Device = .{ .state = &state };
        const s = try source(d, 16);
        defer free(s);
        var batch: B = .{ .gpa = t.allocator };
        var alive = true;
        defer if (alive) batch.deinit();
        for (0..count) |i| try enqueue(&batch, d, &s, i + 1, i + 1 == count, false);
        try t.expectEqual(@as(usize, 0), state.waits);
        try batch.drain();
        try t.expectEqual(@as(usize, 1), state.waits);
        try t.expectEqual(@as(usize, 1), state.heads);
        try t.expectEqual(count * (count + 1) / 2, state.sum);
        batch.deinit();
        alive = false;
        try t.expectEqual(@as(usize, 1), state.waits);
        for (state.jobs[0..state.n]) |j| try t.expectEqual(@as(usize, 1), j.releases);
    }
}
test "Inkling prompt chunks: feature and cache callbacks read only completed chunks" {
    var state: M.State = .{};
    defer state.deinit();
    const d: M.Device = .{ .state = &state };
    const s = try source(d, 16);
    defer free(s);
    var batch: B = .{ .gpa = t.allocator };
    defer batch.deinit();
    for (0..16) |i| {
        try enqueue(&batch, d, &s, i + 1, i == 15, false);
        if (c.needsRead(i == 15, i == 3, i == 9)) {
            try batch.drain();
            for (state.jobs[0..state.n]) |j| try t.expect(j.completed);
        }
    }
    try t.expectEqual(@as(usize, 3), state.waits);
    try t.expectEqual(@as(usize, 1), state.heads);
    try t.expect(c.needsLogits(false, true, false) and c.needsLogits(false, false, true));
}
test "Inkling prompt chunks: cancellation and encoder errors drain before freeing any input" {
    var state: M.State = .{};
    defer state.deinit();
    const d: M.Device = .{ .state = &state };
    const s = try source(d, 16);
    defer free(s);
    var batch: B = .{ .gpa = t.allocator };
    var alive = true;
    defer if (alive) batch.deinit();
    try enqueue(&batch, d, &s, 1, false, false);
    try enqueue(&batch, d, &s, 2, false, false);
    _ = try batch.prepare(d, &s);
    batch.deinit();
    alive = false;
    try t.expectEqual(@as(usize, 1), state.waits);
    try t.expectEqual(@as(usize, 3), state.sum);
    for (state.jobs[0..state.n]) |j| try t.expect(j.completed and j.releases == 1);
}
test "Inkling prompt chunks: early device failure stays sticky even when the last command succeeds" {
    for ([_]bool{ false, true }) |poll| {
        var state: M.State = .{};
        defer state.deinit();
        const d: M.Device = .{ .state = &state };
        const s = try source(d, 16);
        defer free(s);
        var batch: B = .{ .gpa = t.allocator };
        var alive = true;
        defer if (alive) batch.deinit();
        try enqueue(&batch, d, &s, 1, false, true);
        try enqueue(&batch, d, &s, 2, true, false);
        if (poll) state.complete(0);
        if (poll) try t.expectError(error.GpuFailed, batch.prepare(d, &s)) else try t.expectError(error.GpuFailed, batch.drain());
        try t.expectError(error.GpuFailed, batch.prepare(d, &s));
        batch.deinit();
        alive = false;
        for (state.jobs[0..state.n]) |j| try t.expect(j.completed and j.releases == 1);
    }
}
test "Inkling prompt chunks: partial allocation failure frees its inputs and drains prior work" {
    for (1..7) |failed| {
        var state: M.State = .{};
        defer state.deinit();
        const d: M.Device = .{ .state = &state };
        const s = try source(d, 16);
        defer free(s);
        var batch: B = .{ .gpa = t.allocator };
        var alive = true;
        defer if (alive) batch.deinit();
        try enqueue(&batch, d, &s, 1, false, false);
        state.fail_alloc = state.allocations + failed;
        try t.expectError(error.OutOfMemory, batch.prepare(d, &s));
        batch.deinit();
        alive = false;
        try t.expectEqual(@as(usize, 1), state.waits);
        try t.expect(state.jobs[0].completed and state.jobs[0].releases == 1);
    }
}
test "Inkling prompt chunks: completed metadata is reused and grown without another wait" {
    var state: M.State = .{};
    defer state.deinit();
    const d: M.Device = .{ .state = &state };
    const small = try source(d, 16);
    defer free(small);
    const large = try source(d, 64);
    defer free(large);
    var batch: B = .{ .gpa = t.allocator };
    defer batch.deinit();
    try enqueue(&batch, d, &small, 1, false, false);
    state.complete(0);
    try enqueue(&batch, d, &large, 2, true, false);
    try t.expectEqual(@as(usize, 1), batch.entries.items.len);
    inline for (names) |name| try t.expectEqual(@as(usize, 64), @field(batch.entries.items[0].scratch, name).length());
    try t.expectEqual(@as(usize, 0), state.waits);
    try batch.drain();
    try t.expectEqual(@as(usize, 1), state.waits);
}
