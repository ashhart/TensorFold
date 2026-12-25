//! Host tests for EXL3 projection stage dispatch barrier discipline and indexed route selection.
const std = @import("std");
const mtl = @import("metal");
const proj = @import("exl3_projection.zig");
const wave = @import("exl3_projection_wave.zig");

const StageEvent = enum { dispatch, barrier };

const DispatchRecord = struct {
    pipeline: ?mtl.objc.Id,
    grid_w: usize,
    grid_h: usize,
    bound_slot6: ?mtl.objc.Id,
};

const MockEncoder = struct {
    events: [16]StageEvent = undefined,
    len: usize = 0,
    dispatches: [8]DispatchRecord = undefined,
    dispatch_len: usize = 0,
    current_pipeline: ?mtl.objc.Id = null,
    current_slot6: ?mtl.objc.Id = null,

    pub fn setPipeline(self: *MockEncoder, pipe: mtl.Pipeline) void {
        self.current_pipeline = pipe.id;
        self.current_slot6 = null;
    }
    pub fn setBuffer(self: *MockEncoder, buf: mtl.Buffer, _: usize, index: usize) void {
        if (index == 6) self.current_slot6 = buf.id;
    }
    pub fn setValue(_: *MockEncoder, _: anytype, _: usize) void {}
    pub fn dispatchGroups(self: *MockEncoder, grid: mtl.Size, _: mtl.Size) void {
        self.events[self.len] = .dispatch;
        self.len += 1;
        self.dispatches[self.dispatch_len] = .{
            .pipeline = self.current_pipeline,
            .grid_w = grid.width,
            .grid_h = grid.height,
            .bound_slot6 = self.current_slot6,
        };
        self.dispatch_len += 1;
    }
    pub fn dispatchIndirect(self: *MockEncoder, _: anytype, _: usize, _: anytype) void {
        self.events[self.len] = .dispatch;
        self.len += 1;
        self.dispatches[self.dispatch_len] = .{
            .pipeline = self.current_pipeline,
            .grid_w = 0,
            .grid_h = 0,
            .bound_slot6 = self.current_slot6,
        };
        self.dispatch_len += 1;
    }
    pub fn barrier(self: *MockEncoder) void {
        self.events[self.len] = .barrier;
        self.len += 1;
    }
    fn slice(self: *const MockEncoder) []const StageEvent {
        return self.events[0..self.len];
    }
    fn dispatched(self: *const MockEncoder) []const DispatchRecord {
        return self.dispatches[0..self.dispatch_len];
    }
};

fn fakePipeline(tag: usize) mtl.Pipeline {
    return .{ .id = @ptrFromInt(tag) };
}

fn fakeBuffer(tag: usize) mtl.Buffer {
    return .{ .id = @ptrFromInt(tag) };
}

fn expectNoBackToBackBarriers(events: []const StageEvent) !void {
    for (1..events.len) |i| {
        try std.testing.expect(!(events[i - 1] == .barrier and events[i] == .barrier));
    }
}

fn sampleArgs() proj.Args {
    return .{
        .k = 2304,
        .n = 1152,
        .rows = 8,
        .halves = 6,
        .codebook = 2,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 8,
        .indexed = 1,
        .experts = 128,
        .x_stride = 2304,
        .y_stride = 1152,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
}

test "EXL3 stages never emit back-to-back barriers across units and indexed modes" {
    const pipes: proj.Pipelines = .{
        .rotate_in = fakePipeline(0x1000),
        .matmul = fakePipeline(0x2000),
        .rotate_out = fakePipeline(0x3000),
        .prefill = null,
        .route32 = null,
        .lut = fakeBuffer(0x9000),
    };
    const v: proj.View = .{ .buffer = fakeBuffer(0x8000), .offset = 0 };
    const a = sampleArgs();
    const r: proj.Rows = .{ .count = 8, .x_stride = 2304, .y_stride = 1152 };

    const Case = struct {
        middle: proj.Middle,
        want: []const StageEvent,
    };
    const ul: proj.UnitsLaunch = .{
        .pipeline = fakePipeline(0x5000),
        .counts = v,
        .members = v,
        .meta = fakeBuffer(0x7000),
        .arg_word = 0,
        .cap = 512,
        .experts = 128,
    };

    const u_fused_rot = blk: {
        var u = ul;
        u.rotate_in = true;
        u.rotate_out = false;
        u.barriers = true;
        break :blk u;
    };
    const u_fused_hoist = blk: {
        var u = ul;
        u.rotate_in = false;
        u.rotate_out = false;
        u.barriers = true;
        break :blk u;
    };
    const u_par_gate = blk: {
        var u = ul;
        u.rotate_in = false;
        u.rotate_out = false;
        u.barriers = false;
        break :blk u;
    };
    const u_full = blk: {
        var u = ul;
        u.rotate_in = true;
        u.rotate_out = true;
        u.barriers = true;
        break :blk u;
    };
    const u_rot_no_trail = blk: {
        var u = ul;
        u.rotate_in = false;
        u.rotate_out = true;
        u.barriers = false;
        break :blk u;
    };

    const cases = [_]Case{
        .{ .middle = .{ .indexed = true }, .want = &.{ .dispatch, .barrier, .dispatch, .barrier, .dispatch, .barrier } },
        .{ .middle = .{ .units = u_full }, .want = &.{ .dispatch, .barrier, .dispatch, .barrier, .dispatch, .barrier } },
        .{ .middle = .{ .units = u_fused_rot }, .want = &.{ .dispatch, .barrier, .dispatch, .barrier } },
        .{ .middle = .{ .units = u_fused_hoist }, .want = &.{ .dispatch, .barrier } },
        .{ .middle = .{ .units = u_par_gate }, .want = &.{.dispatch} },
        .{ .middle = .{ .units = u_rot_no_trail }, .want = &.{ .dispatch, .barrier, .dispatch } },
    };

    for (cases) |c| {
        var enc: MockEncoder = .{};
        proj.stagesOn(&pipes, &enc, a, v, v, v, v, v, v, v, v, r, c.middle);
        try std.testing.expectEqualSlices(StageEvent, c.want, enc.slice());
        try expectNoBackToBackBarriers(enc.slice());
    }
}

test "EXL3 indexed dispatch: encodeIndexed keeps matmul while encodeIndexedRoute32 selects route32" {
    const t = std.testing;
    std.mem.doNotOptimizeAway(&proj.encodeIndexed);
    std.mem.doNotOptimizeAway(&proj.encodeIndexedRoute32);

    const rot_in = fakePipeline(0x1000);
    const matmul = fakePipeline(0x2000);
    const rot_out = fakePipeline(0x3000);
    const route32 = fakePipeline(0x4000);
    const lut = fakeBuffer(0x9000);
    const pipes: proj.Pipelines = .{
        .rotate_in = rot_in,
        .matmul = matmul,
        .rotate_out = rot_out,
        .prefill = null,
        .route32 = route32,
        .lut = lut,
    };
    const v: proj.View = .{ .buffer = fakeBuffer(0x8000), .offset = 0 };
    const a = sampleArgs();
    const r: proj.Rows = .{ .count = 8, .x_stride = 2304, .y_stride = 1152 };

    // encodeIndexed always dispatches p.matmul even when p.route32 is present and descriptors are aligned.
    {
        var enc: MockEncoder = .{};
        proj.stagesOn(&pipes, &enc, a, v, v, v, v, v, v, v, v, r, proj.indexedMiddle(.matmul, true));
        const ds = enc.dispatched();
        try t.expectEqual(@as(usize, 3), ds.len);
        try t.expectEqual(rot_in.id, ds[0].pipeline.?);
        try t.expectEqual(matmul.id, ds[1].pipeline.?);
        try t.expectEqual(@as(usize, a.n / 16), ds[1].grid_w);
        try t.expectEqual(@as(usize, a.rows), ds[1].grid_h);
        try t.expect(ds[1].bound_slot6 == null);
        try t.expectEqual(rot_out.id, ds[2].pipeline.?);
    }

    // encodeIndexedRoute32 with aligned descriptors dispatches p.route32 (grid width a.n / 32, LUT at slot 6).
    {
        var enc: MockEncoder = .{};
        proj.stagesOn(&pipes, &enc, a, v, v, v, v, v, v, v, v, r, proj.indexedMiddle(.route32, true));
        const ds = enc.dispatched();
        try t.expectEqual(@as(usize, 3), ds.len);
        try t.expectEqual(rot_in.id, ds[0].pipeline.?);
        try t.expectEqual(route32.id, ds[1].pipeline.?);
        try t.expectEqual(@as(usize, a.n / 32), ds[1].grid_w);
        try t.expectEqual(@as(usize, a.rows), ds[1].grid_h);
        try t.expectEqual(lut.id, ds[1].bound_slot6.?);
        try t.expectEqual(rot_out.id, ds[2].pipeline.?);
    }

    // Unaligned descriptors fall back to p.matmul even under IndexedRoute.route32.
    {
        var enc: MockEncoder = .{};
        proj.stagesOn(&pipes, &enc, a, v, v, v, v, v, v, v, v, r, proj.indexedMiddle(.route32, false));
        const ds = enc.dispatched();
        try t.expectEqual(matmul.id, ds[1].pipeline.?);
        try t.expectEqual(@as(usize, a.n / 16), ds[1].grid_w);
    }

    // Grouped indexed rows (a.indexed == 2) stay on p.matmul.
    {
        var grouped = a;
        grouped.indexed = 2;
        var enc: MockEncoder = .{};
        proj.stagesOn(&pipes, &enc, grouped, v, v, v, v, v, v, v, v, r, proj.indexedMiddle(.route32, true));
        const ds = enc.dispatched();
        try t.expectEqual(matmul.id, ds[1].pipeline.?);
    }

    // Missing p.route32 falls back to p.matmul cleanly.
    {
        var no_r32 = pipes;
        no_r32.route32 = null;
        var enc: MockEncoder = .{};
        proj.stagesOn(&no_r32, &enc, a, v, v, v, v, v, v, v, v, r, proj.indexedMiddle(.route32, true));
        const ds = enc.dispatched();
        try t.expectEqual(matmul.id, ds[1].pipeline.?);
    }
}

test "EXL3 small-M dispatch: exact legacy defaults, eligible bounds and routed/indexed exclusion" {
    const row_pipes = [_]mtl.Pipeline{ fakePipeline(0x5000), fakePipeline(0x6000), fakePipeline(0x7000), fakePipeline(0x8000) };
    var p: proj.Pipelines = .{ .rotate_in = fakePipeline(0x1000), .matmul = fakePipeline(0x2000), .rotate_out = fakePipeline(0x3000), .row = fakePipeline(0x4000), .rows = row_pipes, .prefill = fakePipeline(0xa000), .lut = fakeBuffer(0x9000), .gpu_cores = 0 };
    const v: proj.View = .{ .buffer = fakeBuffer(0xb000) };
    for ([_]bool{ false, true }) |on| for (1..34) |rows| for (0..3) |route| {
        p.small_rows = if (on) fakePipeline(0xc000) else null;
        var args = sampleArgs();
        args.rows = @intCast(rows);
        args.indexed = @intFromBool(route == 1);
        args.routed = @intFromBool(route == 2);
        args.repeat = 1;
        var encoder: MockEncoder = .{};
        const r: proj.Rows = .{ .count = rows, .x_stride = args.k, .y_stride = args.n };
        proj.stagesOn(&p, &encoder, args, v, v, v, v, v, v, v, v, r, .{ .indexed = route == 1 });
        const expected = if (route != 0) p.matmul else if (rows == 1) p.row.? else if ((on and rows <= 32) or rows == 2) (if (rows > 16) p.small_rows.? else row_pipes[proj.rowsGroup(rows)]) else if (rows >= 32) p.prefill.? else p.matmul;
        const dot = encoder.dispatched()[1];
        try std.testing.expectEqual(expected.id, dot.pipeline.?);
        if (on and route == 0 and rows >= 2 and rows <= 32) {
            const grid = proj.groups.group(rows).groups(args.n, rows);
            try std.testing.expectEqual(grid.width, dot.grid_w);
            try std.testing.expectEqual(grid.height, dot.grid_h);
        }
        try expectNoBackToBackBarriers(encoder.slice());
    };
}

test "EXL3 stages of a wave: two launches side by side issue the dispatches of one launch each" {
    var pipes: proj.Pipelines = .{
        .rotate_in = fakePipeline(0x1000),
        .matmul = fakePipeline(0x2000),
        .rotate_out = fakePipeline(0x3000),
        .prefill = null,
        .route32 = null,
        .lut = fakeBuffer(0x9000),
    };
    const v: proj.View = .{ .buffer = fakeBuffer(0x8000), .offset = 0 };
    var a = sampleArgs();
    a.routed = 0;
    a.indexed = 0;
    a.rows = 4;
    var b = a;
    b.n = 256;
    const m: proj.Matrix = .{ .trellis = v, .suh = v, .svh = v, .k = a.k, .n = a.n, .width = .{ .halves = 6 } };
    const r: proj.Rows = .{ .count = 4, .x_stride = a.k, .y_stride = a.n };
    const launches = [2]wave.Launch{
        .{ .a = a, .m = m, .x = v, .y = v, .scratch = v, .r = r },
        .{ .a = b, .m = m, .x = v, .y = v, .scratch = .{ .buffer = v.buffer, .offset = 1 << 20 }, .r = r },
    };
    var enc: MockEncoder = .{};
    try std.testing.expect(wave.stages(&pipes, &enc, &launches, true));
    const d = StageEvent.dispatch;
    const bar = StageEvent.barrier;
    try std.testing.expectEqualSlices(StageEvent, &.{ d, d, bar, d, d, bar, d, d, bar }, enc.slice());
    // one launch at a time: the same six dispatches, launch by launch
    var one: MockEncoder = .{};
    for (launches) |l| proj.stagesOn(&pipes, &one, l.a, l.m.trellis, l.m.suh, l.m.svh, l.m.svh, l.scratch, l.x, l.y, l.scratch, l.r, .{ .indexed = false });
    try std.testing.expectEqualSlices(StageEvent, &.{ d, bar, d, bar, d, bar, d, bar, d, bar, d, bar }, one.slice());
    for (0..3) |stage| for (0..2) |i|
        try std.testing.expectEqual(one.dispatched()[i * 3 + stage], enc.dispatched()[stage * 2 + i]);
    // the caller's barrier closes the wave when it asks for none
    var open: MockEncoder = .{};
    try std.testing.expect(wave.stages(&pipes, &open, &launches, false));
    try std.testing.expectEqualSlices(StageEvent, &.{ d, d, bar, d, d, bar, d, d }, open.slice());
    // a routed launch, an indexed one, and one row on the split arm's shared partials: no wave, nothing encoded
    var none: MockEncoder = .{};
    var routed = launches;
    routed[1].a.routed = 1;
    try std.testing.expect(!wave.stages(&pipes, &none, &routed, true));
    routed[1].a = sampleArgs();
    try std.testing.expect(!wave.stages(&pipes, &none, &routed, true));
    pipes.row = fakePipeline(0x4000);
    pipes.row_split = fakePipeline(0x4100);
    pipes.row_reduce = fakePipeline(0x4200);
    pipes.split_partials = fakeBuffer(0x4300);
    pipes.split_k = 16;
    pipes.split_n = 1 << 20;
    var split = launches;
    split[0].a.rows = 1;
    try std.testing.expect(!wave.stages(&pipes, &none, &split, true));
    try std.testing.expectEqual(@as(usize, 0), none.len);
}
