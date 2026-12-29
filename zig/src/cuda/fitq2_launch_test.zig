//! FITQ 2.0 weights and expert tables from records to launches: what is built, and what no launch takes.
const std = @import("std");
const exl3 = @import("exl3.zig");
const ex = @import("exl3_experts.zig");
const tables = @import("fitq2_tiles.zig");
const grouped = @import("grouped.zig");

fn testLayer() ex.Layer {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 9;
    l.dims = 512;
    l.width = 256;
    l.codebook = .mul1;
    return l;
}

/// A record as core's reader gives it, for the cuda module's own tests.
pub fn testRecord(halves: u32, k: usize, n: usize) struct { kind: enum { @"packed", plain8 }, code2: ?enum { fq2, fq2p5, fq3, fq4, fq6 }, rank: u8, shape: [2]usize, unit: f64, rot_in: usize, rot_out: usize } {
    const plain = halves == exl3.fitq + 16;
    return .{
        .kind = if (plain) .plain8 else .@"packed",
        .code2 = switch (halves -% exl3.fitq) {
            4 => .fq2,
            5 => .fq2p5,
            8 => .fq4,
            12 => .fq6,
            else => null,
        },
        .rank = 2,
        .shape = .{ n, k },
        .unit = if (plain) 0 else tables.unit(halves) orelse 0,
        .rot_in = 128,
        .rot_out = if (plain) 1 else 128,
    };
}

test "FITQ 2.0 experts: the largest share an expert's tiles hold is taken, and one block more is refused" {
    for ([_]u32{ 4, 5, 8 }) |h| {
        const s: tables.Side = .{ .halves = exl3.fitq + h, .blocks = 12, .across = 48 };
        const one: u64 = 128 * 48 * 128 * h / 16; // a 128-block's tiles: its weights at h / 2 bits
        for ([_]usize{ 1, 5, 12 }) |held| {
            try std.testing.expectEqual(@as(i32, @intCast(exl3.fitq + h + held * 256)), try s.entry(4096, held * one, held));
            try std.testing.expectError(error.BadExperts, s.entry(4096, held * one, held + 1));
            try std.testing.expectError(error.BadExperts, s.entry(4096, held * one - 1, held));
        }
        try std.testing.expectError(error.BadExperts, s.entry(4096, 64 * one, 13)); // tiles enough, but past a row of inputs
        try std.testing.expectError(error.BadExperts, s.entry(4096, one, 0));
        try std.testing.expectError(error.BadExperts, s.entry(0, one, 1));
        try std.testing.expectError(error.BadExperts, s.entry(4100, one, 1));
    }
    for ([_]u32{ 0, 4, exl3.fitq, exl3.fitq + 6, exl3.fitq + 12, exl3.fitq + 16 }) |h|
        try std.testing.expectError(error.UnsupportedExl3Width, (tables.Side{ .halves = h, .blocks = 12, .across = 48 }).entry(4096, 1 << 40, 1));
}

fn testParts(k: usize, n: usize) tables.Parts {
    return .{ .trellis = .{ .ptr = 4096, .bytes = k * n / 2 }, .suh = .{ .ptr = 1 << 30, .bytes = k * 2 }, .svh = .{ .ptr = 1 << 31, .bytes = n * 4 }, .bias = .{ .ptr = 1 << 32, .bytes = n * 2 }, .k = k, .n = n };
}

/// The 4-bit weight of testParts, for the cuda module's own tests.
pub fn testWeight(k: usize, n: usize) !exl3.Weight {
    return tables.weight(&testRecord(exl3.fitq + 8, k, n), testParts(k, n));
}

test "FITQ 2.0 dense weights: a launch checks the record's terms and the buffers, however the weight was made" {
    const w = try testWeight(512, 384);
    for ([_]exl3.Weight{ w, try w.columns(0, 128), try w.columns(128, 256), try w.pinnedColumns(256, 128) }) |v| {
        try std.testing.expect(exl3.pick(v, 1, true, true, 17) != null);
        try std.testing.expect(exl3.groupable(&.{ v, v }, 1));
    }
    const lin: exl3.Linear = .{ .mod = undefined, .fns = undefined, .rot_in = undefined }; // its choices set, its kernels never reached
    for (0..17) |i| {
        var x = w;
        switch (i) {
            0 => x.fitq = null, // put together by hand
            1 => x.fitq.?.unit = 0.125,
            2 => x.fitq.?.rot_in = 64,
            3 => x.fitq.?.rot_out = 1,
            4 => x.trellis += 16,
            5 => x.suh += 2,
            6 => x.svh += 4,
            7 => x.bias = 0,
            8 => x.n += 128,
            9 => x.k += 128,
            10 => x.stride_k += 1,
            11 => x.stride_nb += 1,
            12 => x.halves = exl3.fitq + 12,
            13 => x.fitq.?.trellis.bytes -= 1,
            14 => x.fitq.?.svh.bytes -= 1,
            15 => x.svh += 128 * 4, // the columns from 128 on, one block more than there is
            else => x.n = 0,
        }
        try std.testing.expectEqual(null, exl3.pick(x, 1, true, true, 17));
        try std.testing.expect(!exl3.groupable(&.{ x, x }, 1));
        if (x.n % 128 == 0 and x.k % 128 == 0) try std.testing.expectError(error.UnsupportedExl3Width, lin.matmul(undefined, x, 0, .bf16, 1, 0, .bf16, 0, 0, 0));
    }
}

test "FITQ 2.0 dense weights: another unit or rotation, a short, null or unaligned buffer, and a shape past i32 are refused" {
    const h = exl3.fitq + 8;
    const r = testRecord(h, 512, 256);
    const Case = struct { p: tables.Parts, want: anyerror };
    var cases: [10]Case = @splat(.{ .p = testParts(512, 256), .want = error.BadScales });
    cases[0].p.suh.ptr = 0;
    cases[1].p.svh.ptr = 0;
    cases[2].p.suh.bytes -= 1;
    cases[3].p.svh.bytes -= 1;
    cases[4].p.svh.ptr += 2;
    cases[5].p.bias.bytes -= 1;
    cases[6] = .{ .p = testParts(512, 384), .want = error.Exl3Shape };
    cases[7].p.trellis.ptr += 8;
    cases[8].p.trellis.bytes -= 1;
    cases[9].p.trellis.ptr = 0;
    for (cases[7..]) |*c| c.want = error.BadTrellis;
    for (cases) |c| try std.testing.expectError(c.want, tables.weight(&r, c.p));
    const wide = testRecord(h, 1 << 31, 128); // its launch takes the shape as i32
    try std.testing.expectError(error.Exl3Shape, tables.weight(&wide, testParts(1 << 31, 128)));
    const huge: tables.Buffer = .{ .ptr = 16, .bytes = std.math.maxInt(u64) };
    try std.testing.expect(!huge.holds(1 << 62, 8, 16) and !huge.holds(std.math.maxInt(u64), 1, 16));
    var x = r;
    x.unit = 0.125;
    try std.testing.expectError(error.UnsupportedFitqUnit, tables.weight(&x, testParts(512, 256)));
    x = r;
    x.rot_out = 64;
    try std.testing.expectError(error.UnsupportedFitqRotation, tables.weight(&x, testParts(512, 256)));
    const narrow = testRecord(exl3.fitq + 4, 512, 256); // the experts' width, which has no dense kernel
    try std.testing.expectError(error.UnsupportedExl3Width, tables.weight(&narrow, testParts(512, 256)));
}

/// A loader's side of Side.table: hands out addresses, and keeps the last width table's first entry.
pub const TestSink = struct {
    next: u64 = 1 << 20,
    first: i32 = 0,

    pub fn put(k: *TestSink, what: enum { ptrs, entries }, bytes: []const u8) !u64 {
        if (what == .entries) k.first = std.mem.readInt(i32, bytes[0..4], .little);
        k.next += 4096;
        return k.next;
    }
};

/// `l`'s checked tables: every expert whole, but up's last a block short; and scales somewhere.
pub fn testTables(l: *ex.Layer) !tables.Tables {
    l.suh_g, l.suh_u, l.suh_d, l.svh_g, l.svh_u, l.svh_d = .{ 16, 32, 48, 64, 80, 96 };
    const w = ex.prompt.widths(l.*);
    var made: [3]tables.Table = undefined;
    var sink: TestSink = .{};
    for (&made, [_]u32{ w.gu, w.gu, w.d }, 0..) |*t, h, i| {
        const side: tables.Side = .{ .halves = h, .blocks = l.width / 128, .across = l.dims / 128 };
        const r = testRecord(h, 1024, 1024);
        var shares: [9]tables.Share = @splat(.{ .ptr = 4096, .bytes = l.width * l.dims * (h - exl3.fitq) / 16, .held = side.blocks });
        if (i == 1) shares[8] = .{ .ptr = 4096, .bytes = shares[8].bytes / 2, .held = side.blocks - 1 };
        t.* = try side.table(std.testing.allocator, &@as([9]@TypeOf(&r), @splat(&r)), &shares, &sink);
    }
    return .{ .gate = made[0], .up = made[1], .down = made[2] };
}

test "a FITQ layer is launched from its own checked tables, by decode and prompts alike, and from no others" {
    var l = testLayer();
    l.uniform_k2_gu = exl3.fitq + 4;
    l.uniform_k2_d = exl3.fitq + 5;
    l.shared_input = true;
    l.fitq = try testTables(&l);
    _ = try ex.fitqKernels(l);
    try std.testing.expect(ex.prompt.eligible(l));
    l.gate, l.up, l.down, l.gate_k2, l.up_k2, l.down_k2 = .{ 1, 3, 5, 7, 9, 11 }; // never launched
    const b = ex.bound(l);
    const t = l.fitq.?;
    try std.testing.expectEqual([6]u64{ t.gate.ptrs, t.up.ptrs, t.down.ptrs, t.gate.entries, t.up.entries, t.down.entries }, [6]u64{ b.gate, b.up, b.down, b.gate_k2, b.up_k2, b.down_k2 });
    const e: ex.Experts = undefined;
    const sc: ex.Scratch = .{ .xg = 0, .xu = 0, .xd = 0, .z = 0, .y = 0, .ids = 0, .count = 0, .members = 0, .rows = 1, .slots = 2 };
    for (0..11) |i| {
        var x = l;
        switch (i) {
            0 => x.fitq = null,
            1 => x.gu_stride = 16, // rows of tiles farther apart than an expert's own
            2 => x.suh_g = 0,
            3 => x.svh_d += 2,
            4 => x.fitq.?.gate.side.halves += 1,
            5 => x.fitq.?.down.entries = 0,
            6 => x.fitq.?.up.ptrs = 0,
            7 => x.experts += 1,
            8 => x.width += 128,
            9 => x.dims += 512,
            else => x.fitq.?.up.side.blocks -= 1,
        }
        try std.testing.expectError(error.UncheckedFitqTables, e.runSlots(undefined, x, 0, x.dims, .bf16, 0, 1, sc));
        try std.testing.expect(!ex.prompt.eligible(x));
        const k: ex.prompt.Kernels = undefined;
        try std.testing.expectError(error.Exl3Shape, k.run(&e, undefined, undefined, x, 0, x.dims, 0, 1, undefined, undefined, 0, null));
    }
    l.uniform_k2_gu = 8; // EXL3's widths with FITQ's tables
    l.uniform_k2_d = 8;
    try std.testing.expectError(error.UnsupportedExl3Width, ex.fitqKernels(l));
    try std.testing.expect(!ex.prompt.eligible(l));
}

/// The table addresses each FITQ product and output step is launched with, by its function's tag.
const Seen = struct {
    const abi = @import("abi.zig");
    const Want = struct { tag: usize, at: []const usize };
    const wants = [_]Want{
        .{ .tag = 10, .at = &.{ 2, 3, 4, 5 } }, // decode: gate and up, then their widths
        .{ .tag = 13, .at = &.{ 12, 13 } }, // their output step: the widths
        .{ .tag = 11, .at = &.{ 2, 3, 4, 5 } }, // down, passed twice
        .{ .tag = 21, .at = &.{ 2, 3, 17, 18 } }, // prompts: gate and up, then their widths
        .{ .tag = 22, .at = &.{ 1, 10 } }, // down and its widths
    };
    var got: [wants.len][4]u64 = undefined;
    var calls: [wants.len]usize = undefined;

    fn launch(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        for (wants, &got, &calls) |w, *g, *n| if (@intFromPtr(f) == w.tag) {
            for (w.at, 0..) |i, j| g[j] = @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*;
            n.* += 1;
        };
        return 0;
    }
};

test "FITQ decode and prompt launches pass the checked tables' addresses, and none of the layer's own" {
    var d: @import("driver.zig").Driver = undefined;
    d.api.cuLaunchKernel = Seen.launch;
    const Fn = @import("module.zig").Function;
    const f = struct {
        fn at(x: *const @import("driver.zig").Driver, tag: usize) Fn {
            return .{ .d = x, .handle = @ptrFromInt(tag) };
        }
    }.at;
    var e: ex.Experts = undefined;
    e.group, e.rot_in, e.fitq_gateup, e.fitq_down = .{ f(&d, 1), f(&d, 1), f(&d, 13), f(&d, 1) };
    for (&e.fitq, 10..) |*x, tag| x.* = f(&d, tag);
    var k: ex.prompt.Kernels = undefined;
    k.fitq = .{ f(&d, 1), f(&d, 21), f(&d, 22) };
    var router: grouped.Router = undefined;
    router.plan_small = f(&d, 1);

    var l = testLayer();
    l.uniform_k2_gu, l.uniform_k2_d, l.shared_input = .{ exl3.fitq + 4, exl3.fitq + 5, true };
    l.fitq = try testTables(&l);
    l.gate, l.up, l.down, l.gate_k2, l.up_k2, l.down_k2 = .{ 1, 3, 5, 7, 9, 11 }; // unchecked: no launch may see them
    const t = l.fitq.?;
    const s: @import("stream.zig").Stream = .{ .d = &d, .handle = null };
    const plan: grouped.Plan = .{ .members = 16, .items = 32, .counts = 48, .rank = 64, .hist = 80 };
    Seen.calls = @splat(0);
    try e.runSlots(s, l, 16, l.dims, .bf16, 32, 1, .{ .xg = 1, .xu = 1, .xd = 1, .z = 1, .y = 1, .ids = 1, .count = 1, .members = 1, .rows = 1, .slots = 2 });
    try std.testing.expectEqual([5]usize{ 1, 1, 1, 0, 0 }, Seen.calls);
    try k.run(&e, router, s, l, 16, l.dims, 32, 1, .{ .xg = 1, .xu = 1, .xd = 1, .rows = 1, .slots = 2 }, plan, 48, null);
    try std.testing.expectEqual([5]usize{ 1, 1, 1, 1, 1 }, Seen.calls);
    const gu = [4]u64{ t.gate.ptrs, t.up.ptrs, t.gate.entries, t.up.entries };
    try std.testing.expectEqual(gu, Seen.got[0]);
    try std.testing.expectEqualSlices(u64, gu[2..], Seen.got[1][0..2]);
    try std.testing.expectEqual([4]u64{ t.down.ptrs, t.down.ptrs, t.down.entries, t.down.entries }, Seen.got[2]);
    try std.testing.expectEqual(gu, Seen.got[3]);
    try std.testing.expectEqualSlices(u64, &.{ t.down.ptrs, t.down.entries }, Seen.got[4][0..2]);
}

test "Side.table uploads what it checked: each share's address and entry, and nothing for a share or record it refuses" {
    const a = std.testing.allocator;
    const side: tables.Side = .{ .halves = exl3.fitq + 4, .blocks = 2, .across = 4 };
    const full: tables.Share = .{ .ptr = 4096, .bytes = 256 * 512 / 4, .held = 2 };
    var r = testRecord(exl3.fitq + 4, 512, 512);
    var sink: TestSink = .{};
    const t = try side.table(a, &[_]@TypeOf(&r){&r}, &.{full}, &sink);
    try std.testing.expectEqual(@as(i32, exl3.fitq + 4 + 2 * 256), sink.first);
    try std.testing.expect(t.ptrs != t.entries and t.entries == sink.next);
    const before = sink.next;
    try std.testing.expectError(error.BadExperts, side.table(a, &[_]@TypeOf(&r){&r}, &.{.{ .ptr = 4096, .bytes = full.bytes / 2, .held = 2 }}, &sink));
    r.unit = 0.125;
    try std.testing.expectError(error.UnsupportedFitqUnit, side.table(a, &[_]@TypeOf(&r){&r}, &.{full}, &sink));
    r = testRecord(exl3.fitq + 5, 512, 512);
    try std.testing.expectError(error.UnsupportedExl3Width, side.table(a, &[_]@TypeOf(&r){&r}, &.{full}, &sink));
    try std.testing.expectEqual(before, sink.next);
}

test "a FITQ layer's widths: one for all or one a side, and every other pairing refused before a launch" {
    const h = exl3.fitq;
    var l = testLayer();
    const Case = struct { all: u32 = 0, gu: u32 = 0, d: u32 = 0, want: ?[2]usize = null, refused: bool = false };
    for ([_]Case{
        .{},
        .{ .all = 8 },
        .{ .gu = 6, .d = 8 },
        .{ .all = h + 4, .want = .{ 0, 0 } },
        .{ .all = h + 8, .gu = h + 8, .want = .{ 2, 2 } },
        .{ .gu = h + 4, .d = h + 5, .want = .{ 0, 1 } },
        .{ .gu = h + 4, .refused = true },
        .{ .d = h + 5, .refused = true },
        .{ .gu = h + 4, .d = 8, .refused = true },
        .{ .all = h + 4, .gu = 8, .d = 8, .refused = true },
        .{ .all = h + 4, .gu = h + 5, .refused = true },
        .{ .all = h + 12, .refused = true },
        .{ .all = h, .refused = true }, // the marker with no width
        .{ .gu = h, .d = h, .refused = true },
        .{ .all = h + 1, .refused = true },
    }) |t| {
        l.uniform_k2, l.uniform_k2_gu, l.uniform_k2_d = .{ t.all, t.gu, t.d };
        l.fitq = if (t.want == null) null else try testTables(&l);
        if (t.refused) {
            try std.testing.expectError(error.UnsupportedExl3Width, ex.fitqKernels(l));
            try std.testing.expect(!ex.prompt.eligible(l));
        } else try std.testing.expectEqual(t.want, try ex.fitqKernels(l));
    }
    l.uniform_k2, l.uniform_k2_gu, l.uniform_k2_d = .{ 0, h + 4, h + 5 };
    l.fitq = try testTables(&l);
    for ([_]exl3.Codebook{ .mcg, .mul1 }) |cb| for ([_]u32{ 0, 1 << 4 }) |mask| {
        l.codebook = cb;
        l.mixed_gu = mask;
        l.shared_input = true;
        const good = cb == .mul1 and mask == 0;
        try std.testing.expectEqual(good, ex.prompt.eligible(l));
        if (good) _ = try ex.fitqKernels(l) else try std.testing.expectError(error.UnsupportedExl3Width, ex.fitqKernels(l));
    };
}
