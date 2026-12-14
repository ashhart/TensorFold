//! Strict frozen-main pairs: H4 jobs of 1-4 rows, both bucket geometries, raw sums and the fused BF16 branch.
const std = @import("std");
const t = std.testing;
const m = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const base = @import("exl3_fast_baseline.zig");
const sup = @import("exl3_fast_test_support.zig");
const Plan = @import("exl3_fast_plan_test.zig").Plan;
const dim = 256;
const Fill = enum { random, cancellation, stress };
const Snapshot = struct {
    gu: []u8,
    down: []u8,
    final: []u8,
    fn deinit(s: @This()) void {
        t.allocator.free(s.gu);
        t.allocator.free(s.down);
        t.allocator.free(s.final);
    }
};
fn changedBit(bytes: []const u8) !void {
    try t.expect(bytes.len > 0);
    const changed = try t.allocator.dupe(u8, bytes);
    defer t.allocator.free(changed);
    changed[0] ^= 1;
    try t.expectError(error.DefaultOutputChanged, base.requireExact(bytes, changed));
}
const Chain = struct {
    device: m.Device,
    queue: m.Queue,
    rows: usize,
    wide: bool,
    weights: [3]sup.MatrixFixture,
    gu_desc: m.Buffer,
    down_desc: m.Buffer,
    x: m.Buffer,
    picks: m.Buffer,
    route_weights: m.Buffer,
    ids: m.Buffer,
    src: m.Buffer,
    shared: m.Buffer,
    output: m.Buffer,
    gu: m.Buffer,
    down: m.Buffer,
    fn run(c: @This(), p: *const fast.Pipelines, candidate: bool) !Snapshot {
        @memset(c.gu.slice(u8, c.gu.length()), 0xa5);
        @memset(c.down.slice(u8, c.down.length()), 0xa5);
        @memset(c.output.slice(u8, c.output.length()), 0xa5);
        const gu_rows = c.rows * 2;
        const gu_offset = try fast.sumsOffset(dim, gu_rows);
        const dn_offset = try fast.sumsOffset(dim, c.rows);
        const cb = c.queue.commandBuffer();
        const e = cb.compute(.serial);
        for (c.weights) |w| ex.useMatrix(e, w.matrix);
        fast.encode.encodeGateUpRoutes(p, e, .{ .buffer = c.picks }, .{ .buffer = c.ids }, .{ .buffer = c.src }, .{ .rows = @intCast(c.rows), .picks = 1, .experts = 1 });
        const gu_experts: ex.Experts = .{ .descriptors = .{ .buffer = c.gu_desc }, .count = 2, .k = dim, .n = dim };
        const dn_experts: ex.Experts = .{ .descriptors = .{ .buffer = c.down_desc }, .count = 1, .k = dim, .n = dim };
        const gu_rows_arg: ex.Rows = .{ .count = gu_rows, .x_stride = dim, .y_stride = dim, .output = .bf16, .input_rows = c.rows, .input_ids = .{ .buffer = c.src }, .routes = .{ .ids = .{ .buffer = c.ids } } };
        const dn_rows_arg: ex.Rows = .{ .count = c.rows, .x_stride = dim, .y_stride = dim, .output = .bf16, .routes = .{ .ids = .{ .buffer = c.picks } } };
        const opts: fast.encode.Options = .{ .no_epilogue = true, .force_bucketed = true, .force_moe128 = c.wide };
        try fast.encode.encodeIndexed(p, e, gu_experts, .{ .buffer = c.x }, .{ .buffer = c.output }, .{ .buffer = c.gu }, gu_rows_arg, opts);
        fast.encode.encodeRotSwiGLUPreRotate(p, e, .{ .buffer = c.gu, .offset = gu_offset }, .{ .buffer = c.gu, .offset = gu_offset + c.rows * dim * 4 }, .{ .buffer = c.route_weights }, .{ .buffer = c.picks }, .{ .buffer = c.ids }, .{ .buffer = c.gu_desc }, .{ .buffer = c.down_desc }, .{ .buffer = c.down }, .{ .rows = @intCast(c.rows), .k = dim, .weighted = 1, .experts = 1, .gateup_experts = 2, .up_row_off = @intCast(c.rows), .act_quant = 1, .limit = 10 });
        var dn_opts = opts;
        dn_opts.prerotated = true;
        try fast.encode.encodeIndexed(p, e, dn_experts, .{ .buffer = c.down }, .{ .buffer = c.output }, .{ .buffer = c.down }, dn_rows_arg, dn_opts);
        fast.encode.encodeRotCombine(p, e, .{ .buffer = c.down, .offset = dn_offset }, .{ .buffer = c.shared }, .{ .buffer = c.picks }, .{ .buffer = c.down_desc }, .{ .buffer = c.output }, .{ .rows = @intCast(c.rows), .n = dim, .picks = 1, .experts = 1, .shared_stride = dim, .y_stride = dim });
        try sup.complete(cb, e);
        const gu_plan = try fast.partialsOffset(dim, dim, gu_rows);
        const dn_plan = try fast.partialsOffset(dim, dim, c.rows);
        const gu_at: *const Plan = @ptrCast(@alignCast(c.gu.contents() + gu_plan));
        const dn_at: *const Plan = @ptrCast(@alignCast(c.down.contents() + dn_plan));
        const selected: usize = if (candidate) 4 else 5;
        try t.expectEqual(@as(u32, 2), gu_at.ind[selected][1]);
        try t.expectEqual(@as(u32, 1), dn_at.ind[selected][1]);
        try t.expectEqual(@as(u32, 0), gu_at.ind[if (candidate) 5 else 4][1]);
        return .{
            .gu = try t.allocator.dupe(u8, c.gu.contents()[gu_offset..][0 .. gu_rows * dim * 4]),
            .down = try t.allocator.dupe(u8, c.down.contents()[dn_offset..][0 .. c.rows * dim * 4]),
            .final = try t.allocator.dupe(u8, c.output.slice(u8, c.rows * dim * 2)),
        };
    }
};
fn cell(device: m.Device, queue: m.Queue, p: *const fast.Pipelines, reference: *const fast.Pipelines, rows: usize, wide: bool, fill: Fill) !void {
    var weights: [3]sup.MatrixFixture = undefined;
    var made: usize = 0;
    defer for (weights[0..made]) |w| w.deinit();
    for (&weights, 0..) |*w, i| {
        w.* = try sup.MatrixFixture.init(device, dim, dim, 4, .mul1, 0x4455 + i * 19, false, false);
        made += 1;
        if (fill != .random) {
            @memset(w.buffers[0].slice(u16, w.buffers[0].length() / 2)[8..], 0xffff);
            @memset(w.buffers[1].slice(f16, dim + 8)[8..], 1);
            @memset(w.buffers[2].slice(f16, dim + 8)[8..], 1);
        }
    }
    const gd = try device.buffer(2 * @sizeOf(ex.ExpertDescriptor), m.ResourceOptions.shared);
    defer gd.deinit();
    const dd = try device.buffer(@sizeOf(ex.ExpertDescriptor), m.ResourceOptions.shared);
    defer dd.deinit();
    gd.slice(ex.ExpertDescriptor, 2)[0] = try ex.descriptor(weights[0].matrix);
    gd.slice(ex.ExpertDescriptor, 2)[1] = try ex.descriptor(weights[1].matrix);
    dd.slice(ex.ExpertDescriptor, 1)[0] = try ex.descriptor(weights[2].matrix);
    const x = try sup.makeInput(device, rows, dim);
    defer x.deinit();
    if (fill != .random) {
        @memset(x.slice(u16, rows * dim), 0);
        for (0..rows) |r| {
            for (0..dim / 128) |b| x.slice(u16, rows * dim)[r * dim + b * 128] = sup.bf16(if (fill == .cancellation and b % 2 != 0) -46336 else 46336);
        }
    }
    const picks = try device.buffer(rows * 4, m.ResourceOptions.shared);
    defer picks.deinit();
    @memset(picks.slice(u32, rows), 0);
    const wt = try device.buffer(rows * 4, m.ResourceOptions.shared);
    defer wt.deinit();
    @memset(wt.slice(f32, rows), 0.25);
    const ids = try device.buffer(rows * 8, m.ResourceOptions.shared);
    defer ids.deinit();
    const src = try device.buffer(rows * 8, m.ResourceOptions.shared);
    defer src.deinit();
    const shared = try device.buffer(rows * dim * 2, m.ResourceOptions.shared);
    defer shared.deinit();
    @memset(shared.slice(u16, rows * dim), sup.bf16(0.125));
    const output = try device.buffer(rows * dim * 2, m.ResourceOptions.shared);
    defer output.deinit();
    const gu = try device.buffer(try fast.scratchBytes(dim, dim, 2 * rows, 1), m.ResourceOptions.shared);
    defer gu.deinit();
    const down = try device.buffer(try fast.scratchBytes(dim, dim, rows, 1), m.ResourceOptions.shared);
    defer down.deinit();
    const c: Chain = .{ .device = device, .queue = queue, .rows = rows, .wide = wide, .weights = weights, .gu_desc = gd, .down_desc = dd, .x = x, .picks = picks, .route_weights = wt, .ids = ids, .src = src, .shared = shared, .output = output, .gu = gu, .down = down };
    const want = try c.run(reference, false);
    defer want.deinit();
    const got = try c.run(p, true);
    defer got.deinit();
    try base.requireExact(want.gu, got.gu);
    try base.requireExact(want.down, got.down);
    try base.requireExact(want.final, got.final);
    try changedBit(got.gu);
    try changedBit(got.down);
    try changedBit(got.final);
    std.debug.print("EXL3_DEFAULT_PAIR rows={d} moe128={} fill={t} raw_sums_equal=true fused_bf16_equal=true bit_controls=red\n", .{ rows, wide, fill });
}
test "pure Metal 3.2 H4 default pairs: frozen main sums and fused branch bytes" {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const text = try base.source(t.allocator);
    defer t.allocator.free(text);
    var reference = try fast.Pipelines.loadSource(device, text, .{});
    defer reference.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    var cells: usize = 0;
    for (1..5) |rows| for ([_]bool{ false, true }) |wide| for ([_]Fill{ .random, .cancellation, .stress }) |fill| {
        try cell(device, queue, &p, &reference, rows, wide, fill);
        cells += 1;
    };
    try t.expectEqual(@as(usize, 24), cells);
}
