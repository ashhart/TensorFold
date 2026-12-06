//! Inkling 2 Mini's EXLR8 jobs read back on the host: every unit from the packed tables equals the core's decodeUnit.
const std = @import("std");
const t = std.testing;
const ex = @import("core").exlr8;
const config = @import("config.zig");
const bind = @import("exlr8_bind.zig");
const jobs = @import("exlr8_jobs.zig");
const written = @import("exlr8_bind_test.zig");
const a = t.allocator;
const Proj = ex.experts.Proj;
const H = jobs.hidden;

fn trellis(tag: u32) !ex.codec.Trellis {
    if (tag & 65536 == 0) return ex.codec.Trellis.init(@intCast(2 * tag), .mcg);
    return ex.codec.Trellis.init(@intCast(tag & 0xFF), @fromBackingInt(@as(u3, @intCast((tag >> 8) & 0xFF))));
}

fn half(l: *const jobs.Layer, at: u32) f32 {
    return l.pack.halves.items[at];
}

/// Unit u of expert e's `p` in HF orientation, read only through the descriptor, the bases, halves and signs.
fn fromTables(l: *const jobs.Layer, e: usize, p: Proj, u: usize, out: []f32) !void {
    const d = l.descriptors[e];
    const down = p == .down;
    const rows: usize = if (down) 128 else H;
    const cols: usize = if (down) H else 128;
    const gu = if (down) d.down[0] else d.gu[@as(usize, @backingInt(p)) * jobs.units + u];
    const spec = try trellis(gu.k);
    const tb = spec.tileBytes();
    const values = try a.alloc(f32, rows * cols);
    defer a.free(values);
    for (0..rows / 16) |ri| for (0..cols / 16) |co| {
        const at = if (down)
            l.pack.bases.items[d.down[co / 8].base + u] + (ri * 8 + co % 8) * tb
        else
            l.pack.bases.items[gu.base + ri / 8] + (ri % 8 * 8 + co) * tb;
        try spec.decode(l.pack.bytes.items[at..][0..tb], values[ri * 16 * cols + co * 16 ..], cols);
    };
    var su: [H]f32 = undefined;
    var sv: [H]f32 = undefined;
    const signs = l.pack.signs.items[l.sign..];
    for (0..rows) |i| su[i] = if (down) half(l, @intCast(d.suh + u * 128 + i)) else @as(f32, @floatFromInt(signs[i])) * half(l, @intCast(gu.in_scale + i / 128));
    for (0..cols) |c| sv[c] = if (down) @as(f32, @floatFromInt(signs[H + c])) * half(l, @intCast(d.sv + c / 128)) else half(l, @intCast(gu.out_scale + c));
    var block: [128 * 128]f32 = undefined;
    for (0..rows / 128) |bi| for (0..cols / 128) |bj| {
        var tile: [128][128]f32 = undefined;
        for (0..128) |k| @memcpy(&tile[k], values[(bi * 128 + k) * cols + bj * 128 ..][0..128]);
        ex.codec.reconstructValuesBlockF32(&tile, su[bi * 128 ..], sv[bj * 128 ..], &block);
        for (0..128) |r| for (0..128) |c| {
            out[(bj * 128 + c) * rows + bi * 128 + r] = block[r * 128 + c];
        };
    };
}

test "Inkling 2 EXLR8 jobs: at Mini's geometry, every unit read through its descriptor equals the core's decodeUnit" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const g: written.Geo = .{ .hidden = H, .units = jobs.units, .experts = 2, .layers = 2 };
    const dir = try written.folder(tmp, mem, "r", g, &.{.{ "mix", "2332" }});
    const c = try written.text(g);
    var why: config.Why = .{};
    var b = try bind.bind(a, t.io, dir, "mix", &c, true, &why);
    defer b.deinit(t.io);
    const want = try mem.alloc(f32, H * 128);
    const got = try mem.alloc(f32, H * 128);
    var compared: usize = 0;
    for (b.layers, 0..) |*layer, li| {
        const src: jobs.Bound = .{ .layer = layer, .document = b.widths.document };
        var l = try jobs.Layer.init(a, src, g.experts);
        defer l.deinit(a);
        for (0..g.experts) |e| for ([_]Proj{ .gate, .up, .down }) |p| for (0..jobs.units) |u| {
            const unit = try src.half(e, p, u);
            const tag = (try unit.spec()).gpuTag();
            try t.expectEqual(b.table.at(li, e, p, u).twice_k, (try unit.spec()).halves);
            try t.expectEqual(tag, if (p == .down) l.descriptors[e].down[0].k else l.descriptors[e].gu[@as(usize, @backingInt(p)) * jobs.units + u].k);
            try ex.experts.decodeUnit(a, .{ .trellis = unit }, want);
            try fromTables(&l, e, p, u, got);
            try t.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
            compared += 1;
        };
    }
    try t.expectEqual(@as(usize, 2 * 2 * 27), compared);
}

test "Inkling 2 EXLR8 jobs: each picked slot takes its expert's jobs, one member each, up rows after every gate row" {
    var ds: [3]jobs.Descriptor = undefined;
    for (&ds, 0..) |*d, e| {
        for (&d.gu, 0..) |*j, i| j.* = .{ .k = 6, .blocks = jobs.blocks, .base = @intCast(1000 * e + i), .y_col = @intCast(i % jobs.units * 128) };
        for (&d.down, 0..) |*j, i| j.* = .{ .k = 4, .blocks = jobs.units, .base = @intCast(5000 * e + i), .raw = 1, .y_col = @intCast(i * 128) };
        d.suh = @intCast(70 + e);
        d.sv = @intCast(90 + e);
    }
    const picks = [_]i32{ 2, 0, 1, 2, 0, 0, 1, 1, 1, 0, 2, 2, 0, 1, 1, 0 };
    const n = picks.len;
    var gu: [n * 2 * jobs.units]jobs.Job = undefined;
    var down: [n * jobs.blocks]jobs.Job = undefined;
    var members: [2 * n]u32 = undefined;
    var suh: [n]u32 = undefined;
    var sv: [n]u32 = undefined;
    try jobs.select(&ds, &picks, &gu, &down, &members, &suh, &sv);
    try t.expectEqual(@as(u32, 1 << 16 | 10), members[10]);
    try t.expectEqual(@as(u32, 10 << 16 | 10), members[n + 10]);
    try t.expectEqual(@as(u32, 72), suh[10]);
    const up = gu[10 * 18 + jobs.units + 3];
    try t.expectEqual(@as(u32, 2000 + jobs.units + 3), up.base);
    try t.expectEqual(@as(u32, n * jobs.intermediate + 3 * 128), up.y_col);
    try t.expectEqual(@as(u32, 1), up.count);
    try t.expectEqual(@as(u32, 10), up.members);
    try t.expectEqual(@as(u32, n + 10), down[10 * jobs.blocks + 17].members);
    try t.expectEqual(@as(u32, 10017), down[10 * jobs.blocks + 17].base);
    try t.expectError(error.Inkling2Exlr8Expert, jobs.select(&ds, &[_]i32{ 3, 0, 0, 0, 0, 0, 0, 0 }, gu[0 .. 8 * 18], down[0 .. 8 * 18], members[0..16], suh[0..8], sv[0..8]));
    try t.expectError(error.Inkling2Exlr8Rows, jobs.select(&ds, picks[0..7], gu[0 .. 7 * 18], down[0 .. 7 * 18], members[0..14], suh[0..7], sv[0..7]));
    // the device copies these with one thread a slot (exlr8_jobs.h); the layout is the core's Job
    try t.expectEqual(@as(usize, 36 * @sizeOf(jobs.Job) + 8), @sizeOf(jobs.Descriptor));
}
