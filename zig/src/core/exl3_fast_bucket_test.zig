//! Which routed launches take the bucketed plan, and that skipping it keeps every byte.
const std = @import("std");
const t = std.testing;
const m = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");
const Book = ex.format.Codebook;
const k = 512;
const n = 256;
const widths = [_]u16{ 4, 5, 6, 8, 10, 12, 3 };

/// One routed launch: its sums and output bytes, and whether the plan kernel wrote its scratch.
const Launch = struct {
    sums: []u8,
    out: []u8,
    planned: bool,
    fn deinit(l: Launch) void {
        t.allocator.free(l.sums);
        t.allocator.free(l.out);
    }
};

const Table = struct {
    mats: [widths.len]sup.MatrixFixture,
    descs: m.Buffer,

    fn init(device: m.Device, books: [widths.len]Book) !Table {
        var s: Table = undefined;
        var made: usize = 0;
        errdefer for (s.mats[0..made]) |w| w.deinit();
        for (&s.mats, widths, books, 0..) |*w, h, book, i| {
            w.* = try sup.MatrixFixture.init(device, k, n, if (book == .inst3) h + h % 2 else h, book, 0x7000 + i * 13, i == 3, i % 2 == 1);
            made += 1;
        }
        s.descs = try device.buffer(widths.len * @sizeOf(ex.ExpertDescriptor), m.ResourceOptions.shared);
        for (s.descs.slice(ex.ExpertDescriptor, widths.len), s.mats) |*d, w| d.* = try ex.descriptor(w.matrix);
        return s;
    }

    fn deinit(s: Table) void {
        for (s.mats) |w| w.deinit();
        s.descs.deinit();
    }

    fn launch(s: Table, device: m.Device, queue: m.Queue, p: *const fast.Pipelines, rows: usize, output: ex.Output, opts: fast.encode.Options) !Launch {
        const routes = try device.buffer(rows * 4, m.ResourceOptions.shared);
        defer routes.deinit();
        for (routes.slice(u32, rows), 0..) |*v, i| v.* = @intCast(i * 3 % widths.len);
        const x = try sup.makeInput(device, rows, k);
        defer x.deinit();
        const y = try device.buffer(rows * n * 4, m.ResourceOptions.shared);
        defer y.deinit();
        const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), m.ResourceOptions.shared);
        defer scratch.deinit();
        @memset(y.slice(u8, y.length()), 0xa5);
        @memset(scratch.slice(u8, scratch.length()), 0xa5);
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (s.mats) |w| ex.useMatrix(e, w.matrix);
        const experts: ex.Experts = .{ .descriptors = .{ .buffer = s.descs }, .count = widths.len, .k = k, .n = n };
        const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = output, .routes = .{ .ids = .{ .buffer = routes } } };
        try fast.encode.encodeIndexed(p, e, experts, .{ .buffer = x }, .{ .buffer = y }, .{ .buffer = scratch }, r, opts);
        try sup.complete(cb, e);
        const plan = scratch.contents()[try fast.partialsOffset(k, n, rows)..][0..96];
        const sums = try t.allocator.dupe(u8, scratch.contents()[try fast.sumsOffset(k, rows)..][0 .. rows * n * 4]);
        errdefer t.allocator.free(sums);
        return .{ .sums = sums, .out = try t.allocator.dupe(u8, y.slice(u8, y.length())), .planned = !std.mem.allEqual(u8, plan, 0xa5) };
    }
};

test "a routed table without mul1 skips the bucketed plan and keeps its bytes" {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    for ([_]Book{ .mcg, .inst3 }) |book| {
        const table = try Table.init(device, @splat(book));
        defer table.deinit();
        for ([_]usize{ 14, 15, 24, 96 }) |rows| for ([_]bool{ false, true }) |wide| for ([_]ex.Output{ .f32, .bf16 }) |output| {
            const direct = try table.launch(device, queue, &p, rows, output, .{ .force_moe128 = wide });
            defer direct.deinit();
            const plan = try table.launch(device, queue, &p, rows, output, .{ .force_moe128 = wide, .force_bucketed = true });
            defer plan.deinit();
            try t.expect(!direct.planned and plan.planned);
            try t.expectEqualSlices(u8, plan.sums, direct.sums);
            try t.expectEqualSlices(u8, plan.out, direct.out);
        };
    }
}

test "one mul1 expert anywhere in a routed table keeps the bucketed plan from 15 rows" {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    for ([_]usize{ 0, widths.len - 1 }) |at| {
        var books: [widths.len]Book = @splat(.mcg);
        books[at] = .mul1;
        const table = try Table.init(device, books);
        defer table.deinit();
        for ([_]usize{ 14, 15 }) |rows| {
            const got = try table.launch(device, queue, &p, rows, .f32, .{});
            defer got.deinit();
            try t.expectEqual(rows >= 15, got.planned);
        }
    }
}
