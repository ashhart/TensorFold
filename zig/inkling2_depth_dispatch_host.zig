//! Record the real depth dispatch, including buffer offsets, ABI values, barriers and unchanged final merge.
const std = @import("std");
const mtl = @import("metal");
const attn = @import("src/families/inkling2/metal/attention.zig");
const p = attn.planning;
const t = std.testing;
const Call = struct {
    pipe: usize = 0,
    buffers: [12]struct { id: usize, off: usize } = undefined,
    values: [64]u8 = @splat(0),
    value_slot: usize = 0,
    grid: mtl.Size = undefined,
    threads: mtl.Size = undefined,
};
const Record = struct {
    calls: [3]Call = @splat(.{}),
    used: usize = 0,
    barriers: usize = 0,
    pub fn setPipeline(e: *Record, pipe: mtl.Pipeline) void {
        e.calls[e.used].pipe = @intFromPtr(pipe.id);
    }
    pub fn setBuffer(e: *Record, buf: mtl.Buffer, off: usize, slot: usize) void {
        e.calls[e.used].buffers[slot] = .{ .id = @intFromPtr(buf.id), .off = off };
    }
    pub fn setValue(e: *Record, value: anytype, slot: usize) void {
        const bytes = std.mem.asBytes(&value);
        @memcpy(e.calls[e.used].values[0..bytes.len], bytes);
        e.calls[e.used].value_slot = slot;
    }
    pub fn dispatchGroups(e: *Record, grid: mtl.Size, threads: mtl.Size) void {
        e.calls[e.used].grid = grid;
        e.calls[e.used].threads = threads;
        e.used += 1;
    }
    pub fn barrier(e: *Record) void {
        std.debug.assert(e.used == e.barriers + 1);
        e.barriers += 1;
    }
};
fn ref(id: usize) attn.Ref {
    return .{ .buf = .{ .id = @ptrFromInt(id) }, .off = id * 64 };
}

test "depth production encoder records raw fold and the unchanged merge with exact offsets" {
    var k: attn.Kernels = undefined;
    k.depth_raw = .{ .id = @ptrFromInt(101) };
    k.depth_fold = .{ .id = @ptrFromInt(102) };
    k.merge = .{ .id = @ptrFromInt(103) };
    const meta = attn.RowMeta{ .pos = ref(1), .seg_of = ref(2), .segs = ref(3), .prompt_segs = ref(4) };
    const l = p.Layer.global(131072);
    for ([_]u32{ 8191, 8192, 16383, 16384, 32767, 65535 }) |pos| {
        var r: Record = .{};
        const stride = p.slotsFor(l, @as(usize, pos) + 1);
        try t.expect(attn.attendDepth(&k, &r, .{ .rows = 1, .last_pos = pos }, l, stride, 64, meta, ref(5), .{ .k = ref(6), .v = ref(7) }, ref(8), ref(9), ref(10), ref(11), ref(12), ref(13), ref(14)));
        try t.expectEqual(@as(usize, 3), r.used);
        try t.expectEqual(@as(usize, 2), r.barriers);
        for (r.calls, 0..) |c, i| try t.expectEqual(@as(usize, 101) + i, c.pipe);
        try t.expectEqual(mtl.Size.of(1, 8, pos / 1024 + 1), r.calls[0].grid);
        try t.expectEqual(mtl.Size.of(256, 1, 1), r.calls[0].threads);
        for ([_]usize{ 5, 6, 7, 8, 9, 4, 10, 11 }, 0..) |id, slot| {
            try t.expectEqual(id, r.calls[0].buffers[slot].id);
            try t.expectEqual(id * 64, r.calls[0].buffers[slot].off);
        }
        const raw_args = std.mem.bytesToValue(p.PromptArgs, r.calls[0].values[0..@sizeOf(p.PromptArgs)]);
        try t.expectEqual(p.PromptArgs{ .heads = 24, .kv_heads = 8, .ring = l.ring, .chunk = 1024, .c0 = 0, .chunks = stride * 16, .scale = 1.0 / @sqrt(@as(f32, 128)) }, raw_args);
        for ([_]usize{ 1, 2 }) |i| {
            try t.expectEqual(mtl.Size.of(24, 1, 1), r.calls[i].grid);
            try t.expectEqual(mtl.Size.of(128, 1, 1), r.calls[i].threads);
            const args = std.mem.bytesToValue(p.MergeArgs, r.calls[i].values[0..@sizeOf(p.MergeArgs)]);
            try t.expectEqual(p.MergeArgs{ .heads = 24, .window = 0, .chunk = 16384, .c0 = 0, .chunks = stride * 16, .subs = if (i == 1) 16 else 1 }, args);
        }
        for ([_]usize{ 10, 11, 1 }, 0..) |id, slot| {
            try t.expectEqual(id, r.calls[1].buffers[slot].id);
            try t.expectEqual(id * 64, r.calls[1].buffers[slot].off);
        }
        try t.expectEqual(@as(usize, 3), r.calls[1].value_slot);
        try t.expectEqual(@as(usize, 6), r.calls[2].value_slot);
        for ([_]usize{ 10, 11, 12, 13, 1, 14 }, 0..) |id, slot| {
            try t.expectEqual(id, r.calls[2].buffers[slot].id);
            try t.expectEqual(id * 64, r.calls[2].buffers[slot].off);
        }
    }
    var r: Record = .{};
    try t.expect(!attn.attendDepth(&k, &r, .{ .rows = 1, .last_pos = 2047 }, l, 1, 64, meta, ref(5), .{ .k = ref(6), .v = ref(7) }, ref(8), ref(9), ref(10), ref(11), ref(12), ref(13), ref(14)));
    try t.expectEqual(@as(usize, 0), r.used);
}
