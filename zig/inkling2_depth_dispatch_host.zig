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
    const l = p.Layer.global(1048576);
    for ([_]u32{ 1023, 2047, 4095, 7167, 8191, 8192, 16383, 16384, 32767, 65535, 65536, 131071, 1048575 }) |pos| {
        var r: Record = .{};
        const stride = p.slotsFor(l, @as(usize, pos) + 1);
        try t.expect(attn.attendDepth(&k, &r, .{ .decode = true, .original = true, .segments = 1 }, .{ .rows = 1, .last_pos = pos }, l, stride, 2048, meta, ref(5), .{ .k = ref(6), .v = ref(7) }, ref(8), ref(9), ref(10), ref(11), ref(12), ref(13), ref(14)));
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
    try t.expect(!attn.attendDepth(&k, &r, .{ .decode = true, .original = true, .segments = 1 }, .{ .rows = 1, .last_pos = 1022 }, l, 1, 64, meta, ref(5), .{ .k = ref(6), .v = ref(7) }, ref(8), ref(9), ref(10), ref(11), ref(12), ref(13), ref(14)));
    try t.expectEqual(@as(usize, 0), r.used);
}

test "depth production request admits a pending single-row verification with the decode hint unset" {
    var k: attn.Kernels = undefined;
    k.depth_raw = .{ .id = @ptrFromInt(101) };
    k.depth_fold = .{ .id = @ptrFromInt(102) };
    k.merge = .{ .id = @ptrFromInt(103) };
    const meta = attn.RowMeta{ .pos = ref(1), .seg_of = ref(2), .segs = ref(3), .prompt_segs = ref(4) };
    const layer = p.Layer.global(1048576);
    for ([_]u32{ 1023, 2047, 4095, 7167, 8191, 16383, 16384, 32767, 65535, 65536, 131071, 1048575 }) |pos| {
        var record: Record = .{};
        const request = attn.depth.Request{ .decode = false, .pending_rows = 1, .original = true, .segments = 1 };
        const stride = p.slotsFor(layer, @as(usize, pos) + 1);
        try t.expect(attn.attendDepth(&k, &record, request, .{ .rows = 1, .last_pos = pos }, layer, stride, 2048, meta, ref(5), .{ .k = ref(6), .v = ref(7) }, ref(8), ref(9), ref(10), ref(11), ref(12), ref(13), ref(14)));
        try t.expectEqual(@as(usize, 3), record.used);
        try t.expectEqual(@as(usize, 2), record.barriers);
        try t.expectEqual(mtl.Size.of(1, 8, pos / 1024 + 1), record.calls[0].grid);
        for (record.calls, 0..) |call, i| try t.expectEqual(@as(usize, 101) + i, call.pipe);
    }
}

test "straight depth verification dispatches both ordered stages and the unchanged merge for every row" {
    var k: attn.Kernels = undefined;
    k.depth_raw = .{ .id = @ptrFromInt(101) };
    k.depth_fold = .{ .id = @ptrFromInt(102) };
    k.merge = .{ .id = @ptrFromInt(103) };
    const meta = attn.RowMeta{ .pos = ref(1), .seg_of = ref(2), .segs = ref(3), .prompt_segs = ref(4) };
    const layer = p.Layer.global(131072);
    for (2..18) |width| {
        const rows: u32 = @intCast(width);
        for ([_]u32{ 1023, 1024, 2047, 2048, 4095, 4096, 5119, 16384 - rows, 16385 - rows, 32768, 49152, 65536 - rows, 65536, 65537 }) |first| {
            const pos = first + rows - 1;
            const chunks = p.slotsFor(layer, pos + 1);
            const stride = 16 * chunks;
            const req = attn.depth.Request{ .decode = false, .pending_rows = width, .original = true, .segments = 1, .verify_slots = 32 * 24 * 64 };
            var record: Record = .{};
            const served = attn.attendDepth(&k, &record, req, .{ .rows = rows, .last_pos = pos }, layer, chunks, 1024, meta, ref(5), .{ .k = ref(6), .v = ref(7) }, ref(8), ref(9), ref(10), ref(11), ref(12), ref(13), ref(14));
            try t.expectEqual(rows <= 16 and first >= 2048 and first <= 65536, served);
            if (!served) {
                try t.expectEqual(@as(usize, 0), record.used);
                try t.expectEqual(@as(usize, 0), record.barriers);
                continue;
            }
            try t.expectEqual(@as(usize, 3), record.used);
            try t.expectEqual(@as(usize, 2), record.barriers);
            const raw = record.calls[0];
            try t.expectEqual(mtl.Size.of(1, 8, pos / 1024 + 1), raw.grid);
            try t.expectEqual(@as(usize, 4), raw.buffers[5].id);
            try t.expectEqual(stride, std.mem.bytesToValue(p.PromptArgs, raw.values[0..@sizeOf(p.PromptArgs)]).chunks);
            for (record.calls[1..], 1..) |call, i| {
                try t.expectEqual(101 + i, call.pipe);
                try t.expectEqual(mtl.Size.of(rows * 24, 1, 1), call.grid);
                try t.expectEqual(@as(usize, 1), call.buffers[2 * i].id);
                const args = std.mem.bytesToValue(p.MergeArgs, call.values[0..@sizeOf(p.MergeArgs)]);
                try t.expectEqual(p.MergeArgs{ .heads = 24, .window = 0, .chunk = 16384, .c0 = 0, .chunks = stride, .subs = if (i == 1) 16 else 1 }, args);
            }
        }
    }
}

test "depth production request rejects prefill drafts batched and non-original routes before encoding" {
    const Case = struct { request: attn.depth.Request, rows: u32 = 1, pos: u32 = 16384, capacity: u32 = 64 };
    const served = attn.depth.Request{ .decode = false, .pending_rows = 1, .original = true, .segments = 1 };
    const cases = [_]Case{
        .{ .request = .{ .decode = false, .original = true, .segments = 1 } },
        .{ .request = .{ .decode = false, .pending_rows = 2, .original = true, .segments = 1 } },
        .{ .request = .{ .decode = false, .pending_rows = 1, .original = false, .segments = 1 } },
        .{ .request = .{ .decode = false, .pending_rows = 1, .original = true, .segments = 2 } },
        .{ .request = served, .rows = 2 },
        .{ .request = served, .pos = 1022 },
        .{ .request = .{ .decode = false, .pending_rows = 2, .original = true, .segments = 1 }, .rows = 2 },
        .{ .request = .{ .decode = false, .pending_rows = 16, .original = true, .segments = 1 }, .rows = 16 },
        .{ .request = served, .pos = 65536 },
        .{ .request = served, .capacity = 31 },
    };
    const k: attn.Kernels = undefined;
    const meta = attn.RowMeta{ .pos = ref(1), .seg_of = ref(2), .segs = ref(3), .prompt_segs = ref(4) };
    const layer = p.Layer.global(131072);
    for (cases) |case| {
        var record: Record = .{};
        const stride = p.slotsFor(layer, @as(usize, case.pos) + 1);
        try t.expect(!attn.attendDepth(&k, &record, case.request, .{ .rows = case.rows, .last_pos = case.pos }, layer, stride, case.capacity, meta, ref(5), .{ .k = ref(6), .v = ref(7) }, ref(8), ref(9), ref(10), ref(11), ref(12), ref(13), ref(14)));
        try t.expectEqual(@as(usize, 0), record.used);
        try t.expectEqual(@as(usize, 0), record.barriers);
    }
}
