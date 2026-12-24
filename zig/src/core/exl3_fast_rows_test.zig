//! A halves-5 mcg routed table: rows grouped by expert, and the one-width 32-column kernel, keep narrow32's bits.
const std = @import("std");
const t = std.testing;
const m = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");
const sources = @import("kernel_sources");

const experts = 12;
const max_slots = fast.moe_rows_max_slots;

const Job = extern struct { expert: u32, count: u32, rows: [4]u32 };
const Plan = extern struct { ind: [4][4]u32, jobs: [2 * max_slots]Job };

const Mode = enum { narrow32, one_width, grouped };

/// Gate matrix e at e and up matrix e at experts + e, as the DeepSeek loader lays a layer's table out.
const Table = struct {
    mats: [2 * experts]sup.MatrixFixture,
    descs: m.Buffer,
    k: usize,
    n: usize,

    fn init(device: m.Device, k: usize, n: usize, unaligned: bool) !Table {
        var s: Table = undefined;
        s.k = k;
        s.n = n;
        var made: usize = 0;
        errdefer for (s.mats[0..made]) |w| w.deinit();
        for (&s.mats, 0..) |*w, i| {
            w.* = try sup.MatrixFixture.init(device, k, n, 5, .mcg, 0x51a7 + i * 29 + k, unaligned and i % 2 == 1, i % 3 == 0);
            made += 1;
        }
        s.descs = try device.buffer(s.mats.len * @sizeOf(ex.ExpertDescriptor), m.ResourceOptions.shared);
        for (s.descs.slice(ex.ExpertDescriptor, s.mats.len), s.mats) |*d, w| d.* = try ex.descriptor(w.matrix);
        return s;
    }

    fn deinit(s: Table) void {
        for (s.mats) |w| w.deinit();
        s.descs.deinit();
    }
};

const Out = struct {
    sums: []u8,
    plans: [2]Plan,

    fn deinit(o: Out) void {
        t.allocator.free(o.sums);
    }
};

/// Raw FP16 rows: any bit pattern (every NaN, both infinities, subnormals) or, `finite`, any but those.
fn fillRows(x: []u16, finite: bool, seed: u64) void {
    var s: u64 = seed | 1;
    for (x, 0..) |*v, i| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.* = @truncate(s >> 20);
        if (finite and v.* & 0x7c00 == 0x7c00) v.* &= 0xbfff;
        if (i % 3 == 0) v.* = @bitCast(@as(f16, @floatCast((@as(f32, @floatFromInt(i % 61)) - 30.0) / 64.0)));
    }
}

/// One routed pass's raw FP32 sums over raw FP16 rows; `gate_up` routes the picks' expansion over 2 x experts.
fn pass(device: m.Device, queue: m.Queue, p: *const fast.Pipelines, tb: *const Table, picks: []const u32, gate_up: bool, mode: Mode, finite: bool) !Out {
    const slots = picks.len;
    const rows = if (gate_up) 2 * slots else slots;
    const pk = try device.buffer(slots * 4, m.ResourceOptions.shared);
    defer pk.deinit();
    @memcpy(pk.slice(u32, slots), picks);
    const routes = try device.buffer(rows * 4, m.ResourceOptions.shared);
    defer routes.deinit();
    for (routes.slice(u32, rows), 0..) |*v, i| {
        const pick = picks[i % slots];
        v.* = if (i >= slots and pick < experts) pick + experts else pick;
    }
    const x = try device.buffer(rows * tb.k * 2, m.ResourceOptions.shared);
    defer x.deinit();
    fillRows(x.slice(u16, rows * tb.k), finite, 0x9e37 + rows);
    const scratch = try device.buffer(try fast.scratchBytes(tb.k, tb.n, rows, 1), m.ResourceOptions.shared);
    defer scratch.deinit();
    @memset(scratch.slice(u8, scratch.length()), 0xa5);
    const plan_off = try fast.partialsOffset(tb.k, tb.n, rows);
    const plans: ex.View = .{ .buffer = scratch, .offset = plan_off };

    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    for (tb.mats) |w| ex.useMatrix(e, w.matrix);
    if (mode == .grouped) {
        try fast.encode.encodeRowsPlan(p, e, .{ .buffer = pk }, plans, .{ .slots = @intCast(slots), .experts = experts, .gu_n = @intCast(tb.n), .dn_n = @intCast(tb.n) });
        e.barrier();
    }
    const table: ex.Experts = .{ .descriptors = .{ .buffer = tb.descs }, .count = if (gate_up) 2 * experts else experts, .k = tb.k, .n = tb.n };
    const r: ex.Rows = .{ .count = rows, .x_stride = tb.k, .y_stride = tb.n, .routes = .{ .ids = .{ .buffer = routes } } };
    const mine: ex.View = .{ .buffer = scratch, .offset = plan_off + (if (gate_up) fast.moe_rows_plan_bytes else 0) };
    try fast.encode.encodeIndexed(p, e, table, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch }, r, .{
        .prerotated = true,
        .no_epilogue = true,
        .no_mul1 = true,
        .h5_mcg = mode != .narrow32,
        .rows_plan = if (mode == .grouped) mine else null,
    });
    try sup.complete(cb, e);

    var out: Out = .{ .sums = undefined, .plans = undefined };
    @memcpy(std.mem.asBytes(&out.plans), scratch.contents()[plan_off..][0 .. 2 * @sizeOf(Plan)]);
    if (mode != .grouped) for (std.mem.asBytes(&out.plans)) |b| try t.expectEqual(@as(u8, 0xa5), b);
    out.sums = try t.allocator.dupe(u8, scratch.contents()[try fast.sumsOffset(tb.k, rows)..][0 .. rows * tb.n * 4]);
    return out;
}

/// Each slot with a pick in range sits in one job of its expert, in slot order; a record names its jobs and grid.
fn census(plans: *const [2]Plan, picks: []const u32, n: usize) !void {
    const slots = picks.len;
    var seen: [3 * max_slots]u8 = @splat(0);
    for (plans, 0..) |*pl, pi| {
        var first: u32 = 0;
        for (pl.ind, 0..) |ind, b| {
            const tiles: usize = if (b < 2) 2 else 1;
            try t.expectEqual(first, ind[3]);
            try t.expectEqual(@as(u32, @intCast(if (ind[1] == 0) 0 else n / (16 * tiles))), ind[0]);
            try t.expectEqual(@as(u32, @intFromBool(ind[1] != 0)), ind[2]);
            for (pl.jobs[first..][0..ind[1]]) |job| {
                try t.expectEqual(@as(u32, @intCast(b + 1)), job.count);
                for (job.rows[0..job.count], 0..) |row, i| {
                    const up = pi == 1 and row >= slots;
                    try t.expect(row < (pi + 1) * slots and up == (job.expert >= experts));
                    try t.expectEqual(job.expert, picks[row % slots] + @as(u32, if (up) experts else 0));
                    if (i > 0) try t.expect(row > job.rows[i - 1]);
                    seen[pi * slots + row] += @as(u8, 1) << @intCast(pi);
                }
            }
            first += ind[1];
        }
    }
    for (picks, 0..) |e, i| {
        const want: [3]u8 = if (e < experts) .{ 1, 2, 2 } else .{ 0, 0, 0 };
        try t.expectEqualSlices(u8, &want, &[3]u8{ seen[i], seen[slots + i], seen[2 * slots + i] });
    }
}

/// Pick lists: one expert, six experts picked one to four times, 108 slots, picks out of range, uneven counts.
fn pattern(buf: *[max_slots]u32, which: usize) []const u32 {
    const lens = [_]usize{ 1, 2, 6, 12, 18, 24, max_slots, 31, 47 };
    const out = buf[0..lens[which]];
    for (out, 0..) |*v, i| v.* = switch (which) {
        0, 1 => 7,
        2, 3, 4, 5 => @intCast(i % 6),
        6 => @intCast(i * 5 % experts),
        7 => if (i % 11 == 7) 0xffff_ffff else if (i % 13 == 5) @intCast(2 * experts + i) else @intCast(i * i % 7),
        else => @intCast((i * 7 + i / 5) % experts),
    };
    return out;
}

test "a halves-5 mcg table's rows grouped by expert, and its one-width kernel, keep narrow32's sums" {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    var buf: [max_slots]u32 = undefined;
    var values: usize = 0;
    // 9 and 22 K blocks a slice: the four-, two- and one-block steps of the grouped loop all run
    for ([_][2]usize{ .{ 1152, 256 }, .{ 2816, 384 } }) |kn| for ([_]bool{ false, true }) |unaligned| {
        const tb = try Table.init(device, kn[0], kn[1], unaligned);
        defer tb.deinit();
        for (0..9) |which| for ([_]bool{ false, true }) |gate_up| for ([_]bool{ true, false }) |finite| {
            const picks = pattern(&buf, which);
            const want = try pass(device, queue, &p, &tb, picks, gate_up, .narrow32, finite);
            defer want.deinit();
            const one = try pass(device, queue, &p, &tb, picks, gate_up, .one_width, finite);
            defer one.deinit();
            const got = try pass(device, queue, &p, &tb, picks, gate_up, .grouped, finite);
            defer got.deinit();
            try t.expectEqualSlices(u8, want.sums, one.sums);
            try t.expectEqualSlices(u8, want.sums, got.sums);
            try census(&got.plans, picks, kn[1]);
            values += 2 * want.sums.len / 4;
        };
    };
    std.debug.print("PASS halves-5 mcg routed rows: {d} FP32 sums equal narrow32's, grouped and one-width, aligned/unaligned\n", .{values});
}

test "control: a grouped job that drops its last K slice is not narrow32's sums, for jobs of one to four rows" {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    const text = try std.fmt.allocPrint(t.allocator, "#define TF_FAST_CTL 2\n{s}", .{sources.core_exl3_fast});
    defer t.allocator.free(text);
    var bad = try fast.Pipelines.loadSource(device, text, .{});
    defer bad.deinit();
    const tb = try Table.init(device, 1152, 256, false);
    defer tb.deinit();
    var buf: [max_slots]u32 = undefined;
    for (2..6) |which| {
        const picks = pattern(&buf, which);
        const want = try pass(device, queue, &p, &tb, picks, false, .narrow32, true);
        defer want.deinit();
        const got = try pass(device, queue, &bad, &tb, picks, false, .grouped, true);
        defer got.deinit();
        try t.expectEqual(@as(u32, 6), got.plans[0].ind[which - 2][1]);
        var differ: usize = 0;
        for (std.mem.bytesAsSlice(u32, want.sums), std.mem.bytesAsSlice(u32, got.sums)) |a, b| differ += @intFromBool(a != b);
        try t.expect(differ > want.sums.len / 8);
    }
}

test "a rows plan is refused by every routed launch that would not run it" {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    const tb = try Table.init(device, 1152, 256, false);
    defer tb.deinit();
    const rows = 18;
    const buf = try device.buffer(try fast.scratchBytes(tb.k, tb.n, rows, 1), m.ResourceOptions.shared);
    defer buf.deinit();
    const v: ex.View = .{ .buffer = buf };
    const plan: ex.View = .{ .buffer = buf, .offset = try fast.partialsOffset(tb.k, tb.n, rows) };
    const table: ex.Experts = .{ .descriptors = .{ .buffer = tb.descs }, .count = experts, .k = tb.k, .n = tb.n };
    const r: ex.Rows = .{ .count = rows, .x_stride = tb.k, .y_stride = tb.n, .routes = .{ .ids = v } };
    const ok: fast.encode.Options = .{ .prerotated = true, .no_epilogue = true, .no_mul1 = true, .h5_mcg = true, .rows_plan = plan };
    var bad: [5]fast.encode.Options = @splat(ok);
    bad[0].no_mul1 = false; // 15 rows and up would take the bucketed planner, which writes the plan's bytes
    bad[1].force_bucketed = true;
    bad[2].h5_mcg = false;
    bad[3].force_moe128 = true;
    bad[4].force_narrow16 = true;
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    for (bad) |o| try t.expectError(error.InvalidExl3Rows, fast.encode.encodeIndexed(&p, e, table, v, v, v, r, o));
    try sup.complete(cb, e);
}
