//! The decode funnel's plan against main's launches, its refusals, and its windows bit for bit against main's rows.
const std = @import("std");
const funnel = @import("shared_nax_funnel.zig");
const ref = @import("shared_nax_funnel_ref.zig");
const fp8_rows = @import("fp8_rows.zig");
const fp8_tile = @import("fp8_tile.zig");
const fp8_mma = @import("fp8_mma.zig");
const pipelines = @import("pipelines.zig");

const Launch = funnel.Launch;
const Proj = funnel.Proj;
const t = std.testing;

/// The release decode's dense FP8 launches of one layer for one stream (inputs base + 0..4), by `Ctx.lin` and moe.
fn release(base: u32, rows: u32) [8]Launch {
    const p = [_]Proj{
        .{ .id = 0, .k = 5120, .n = 1280 }, // wq_a on hq
        .{ .id = 1, .k = 5120, .n = 512 }, // wkv on hq
        .{ .id = 2, .k = 1280, .n = 32768 }, // wq_b on qrq
        .{ .id = 3, .k = 1280, .n = 4096 }, // ix_wq_b on qrq
        .{ .id = 4, .k = 5120, .n = 2304 }, // shared w1 on hq2
        .{ .id = 5, .k = 5120, .n = 2304 }, // shared w3 on hq2
        .{ .id = 6, .k = 2304, .n = 5120 }, // shared w2 on sactq
        .{ .id = 7, .k = 8192, .n = 5120 }, // wo_b on ob
    };
    const at = [_]u32{ 0, 0, 1, 1, 2, 2, 3, 4 };
    var out: [8]Launch = undefined;
    for (&out, p, at) |*l, q, i| l.* = .{ .input = base + i, .rows = rows, .proj = q };
    return out;
}

/// Every launch once; each member inside its window and its rows and columns apart from the others'.
fn covers(p: funnel.Plan, ls: []const Launch) !void {
    var seen: [funnel.max_launches]u8 = @splat(0);
    for (p.windows, 0..) |w, wi| {
        for (p.members[w.first..][0..w.count], 0..) |m, i| {
            const l = ls[m.launch];
            seen[m.launch] += 1;
            try t.expectEqual(@as(u32, @intCast(wi)), m.window);
            try t.expectEqual(w.k, l.proj.k);
            try t.expect(m.row + l.rows <= w.rows and m.col + l.proj.n <= w.cols);
            for (p.members[w.first..][0..i]) |o| {
                const q = ls[o.launch];
                const rows_apart = m.row >= o.row + q.rows or o.row >= m.row + l.rows;
                const cols_apart = m.col >= o.col + q.proj.n or o.col >= m.col + l.proj.n;
                try t.expect(rows_apart or cols_apart);
            }
        }
    }
    for (seen[0..ls.len]) |s| try t.expectEqual(@as(u8, 1), s);
}

test "dsv41 shared nax funnel: constants are the decode kernels' own" {
    try t.expectEqual(funnel.exact_rows, fp8_rows.max_rows);
    try t.expectEqual(funnel.exact_rows, fp8_tile.max_rows);
    try t.expectEqual(funnel.exact_rows, pipelines.max_rows);
    try t.expectEqual(funnel.nax_tile, fp8_mma.nax_tile);
    var k: u32 = 32;
    while (k <= funnel.max_k) : (k += 32) {
        const split = fp8_rows.splitOf(k);
        try t.expectEqual(@as(u32, if (split == 4) 8 else 32), ref.perTile(k));
        try fp8_rows.check(.{ .k = k, .n = 32, .rows = funnel.max_rows, .split = split });
    }
    try t.expectError(error.BadFp8Shape, fp8_rows.check(.{ .k = funnel.max_k + 32, .n = 32, .rows = 2, .split = 1 }));
}

test "dsv41 shared nax funnel: the release layer's launches, one stream and four" {
    const a = t.allocator;
    const one = release(0, 4);
    var p = try funnel.plan(a, .{ .enabled = true, .launches = &one });
    defer p.deinit(a);
    try covers(p, &one);
    try t.expectEqual(@as(u32, 8), p.launches);
    try t.expectEqual(@as(u32, 5), p.dispatches);
    const cols = [_]u32{ 1280 + 512, 32768 + 4096, 2304 * 2, 5120, 5120 };
    for (p.windows, cols) |w, c| try t.expectEqual(c, w.cols);
    try t.expectEqual(@as(u64, 133_824_000), p.launch_weight_bytes);
    try t.expectEqual(p.launch_weight_bytes, p.weight_bytes);
    try t.expectEqual(@as(u64, 4 * 36864 * 4), p.staging);
    var four: [32]Launch = undefined;
    for (0..4) |s| four[s * 8 ..][0..8].* = release(@intCast(5 * s), 4);
    var q = try funnel.plan(a, .{ .enabled = true, .launches = &four });
    defer q.deinit(a);
    try covers(q, &four);
    try t.expectEqual(@as(u32, 32), q.launches);
    try t.expectEqual(@as(u32, 5), q.dispatches);
    try t.expectEqual(4 * p.weight_bytes, q.launch_weight_bytes);
    try t.expectEqual(p.weight_bytes, q.weight_bytes);
    try t.expectEqual(@as(u64, 16 * 1280 * 2 + 16 * 36864 * 4), q.staging);
    for (q.windows) |w| try t.expectEqual(@as(u32, 16), w.rows);
    for (0..4) |s| four[s * 8 ..][0..8].* = release(@intCast(5 * s), 8);
    var r = try funnel.plan(a, .{ .enabled = true, .launches = &four });
    defer r.deinit(a);
    try covers(r, &four);
    try t.expectEqual(@as(u32, 10), r.dispatches);
    try t.expectEqual(2 * p.weight_bytes, r.weight_bytes);
}

test "dsv41 shared nax funnel: off, it plans main's launches in main's order" {
    const a = t.allocator;
    var four: [32]Launch = undefined;
    for (0..4) |s| four[s * 8 ..][0..8].* = release(@intCast(5 * s), 3);
    var p = try funnel.plan(a, .{ .launches = &four });
    defer p.deinit(a);
    try covers(p, &four);
    try t.expectEqual(p.launches, p.dispatches);
    try t.expectEqual(p.launch_weight_bytes, p.weight_bytes);
    try t.expectEqual(@as(u64, 0), p.staging);
    for (p.windows, p.members, four, 0..) |w, m, l, i| {
        try t.expectEqual(@as(u32, @intCast(i)), m.launch);
        try t.expect(w.rows == l.rows and w.cols == l.proj.n and m.row == 0 and m.col == 0);
    }
}

test "dsv41 shared nax funnel: refuses what no exact window runs" {
    const a = t.allocator;
    const ok: Launch = .{ .input = 0, .rows = 2, .proj = .{ .id = 0, .k = 64, .n = 32 } };
    const Case = struct { e: funnel.Error, ls: []const Launch, arith: funnel.Arith = .chain_tree, cap: u32 = 16 };
    const big: u32 = std.math.maxInt(u32) - 31;
    var many: [funnel.max_launches + 1]Launch = undefined;
    for (&many, 0..) |*l, i| l.* = .{ .input = @intCast(i), .rows = 2, .proj = ok.proj };
    const cases = [_]Case{
        .{ .e = error.BadRows, .ls = &.{.{ .input = 0, .rows = 1, .proj = ok.proj }} },
        .{ .e = error.BadRows, .ls = &.{.{ .input = 0, .rows = 9, .proj = ok.proj }} },
        .{ .e = error.BadGeometry, .ls = &.{.{ .input = 0, .rows = 2, .proj = .{ .id = 0, .k = 0, .n = 32 } }} },
        .{ .e = error.BadGeometry, .ls = &.{.{ .input = 0, .rows = 2, .proj = .{ .id = 0, .k = 48, .n = 32 } }} },
        .{ .e = error.BadGeometry, .ls = &.{.{ .input = 0, .rows = 2, .proj = .{ .id = 0, .k = 32800, .n = 32 } }} },
        .{ .e = error.BadGeometry, .ls = &.{.{ .input = 0, .rows = 2, .proj = .{ .id = 0, .k = 64, .n = 48 } }} },
        .{ .e = error.BadGeometry, .ls = &.{ ok, .{ .input = 1, .rows = 2, .proj = .{ .id = 0, .k = 64, .n = 64 } } } },
        .{ .e = error.BadInput, .ls = &.{ ok, .{ .input = 0, .rows = 3, .proj = .{ .id = 1, .k = 64, .n = 32 } } } },
        .{ .e = error.BadInput, .ls = &.{ ok, .{ .input = 0, .rows = 2, .proj = .{ .id = 1, .k = 96, .n = 32 } } } },
        .{ .e = error.Duplicate, .ls = &.{ ok, ok } },
        .{ .e = error.InexactArithmetic, .ls = &.{ok}, .arith = .nax_blocked },
        .{ .e = error.UnsupportedWindow, .ls = &.{ok}, .cap = 7 },
        .{ .e = error.UnsupportedWindow, .ls = &.{ok}, .cap = 17 },
        .{ .e = error.UnsupportedWindow, .ls = &.{ok}, .cap = 64 },
        .{ .e = error.TooManyLaunches, .ls = &many },
        .{ .e = error.Overflow, .ls = &.{
            .{ .input = 0, .rows = 2, .proj = .{ .id = 0, .k = 32, .n = big } },
            .{ .input = 0, .rows = 2, .proj = .{ .id = 1, .k = 32, .n = big } },
        } },
    };
    for (cases) |c| {
        try t.expectError(c.e, funnel.plan(a, .{ .enabled = true, .launches = c.ls, .arith = c.arith, .window_rows = c.cap }));
        if (c.e != error.Overflow) try t.expectError(c.e, funnel.plan(a, .{ .launches = c.ls, .arith = c.arith, .window_rows = c.cap }));
    }
    const two = [_]Launch{ ok, .{ .input = 1, .rows = 2, .proj = ok.proj } };
    var p = try funnel.plan(a, .{ .enabled = true, .launches = &two });
    const need = p.staging;
    p.deinit(a);
    try t.expectEqual(@as(u64, 4 * 64 * 2 + 4 * 64 * 4), need);
    try t.expectError(error.StagingExceeded, funnel.plan(a, .{ .enabled = true, .launches = &two, .staging_bytes = need - 1 }));
    var q = try funnel.plan(a, .{ .enabled = true, .launches = &two, .staging_bytes = need });
    q.deinit(a);
}

test "dsv41 shared nax funnel: plans under every allocation failure" {
    const ls = release(0, 4) ++ release(5, 4) ++ release(10, 4);
    try t.checkAllAllocationFailures(t.allocator, struct {
        fn run(a: std.mem.Allocator, launches: []const Launch) !void {
            var p = try funnel.plan(a, .{ .enabled = true, .launches = launches });
            p.deinit(a);
        }
    }.run, .{@as([]const Launch, &ls)});
}

test "dsv41 shared nax funnel: the oracle's weights are the kernel's fast-path values through scale code 246" {
    for (0..247) |sc| for (0..256) |c| {
        const byte: u8 = @intCast(c);
        if (byte & 0x7F == 0x7F) continue;
        try t.expectEqual(@as(u32, @bitCast(ref.e4m3(byte) * ref.e8m0(@intCast(sc)))), @as(u32, @bitCast(fast(byte, @intCast(sc)))));
    };
    // fp8_rows and fp8_tile still take the fast path at code 247, where 256 * 2^120 is already infinite in fp32
    try t.expect(std.math.isInf(fast(0x38, 247)) and std.math.isNan(fast(0, 247)));
    try t.expect(ref.e4m3(0x38) * ref.e8m0(247) == 0x1p120 and ref.e4m3(0) * ref.e8m0(247) == 0);
}

/// The kernels' fast-path weight: the code's seven magnitude bits as a half (value / 256), times 256 * scale.
fn fast(byte: u8, sc: u8) f32 {
    const h: f16 = @bitCast(@as(u16, byte & 0x7F) << 7 | @as(u16, byte & 0x80) << 8);
    return @as(f32, h) * (ref.e8m0(sc) * 256);
}

/// Main's rows and the plan's windows over the same deterministic data; whether every output's bits agree.
fn same(ls: []const Launch, cap: u32, f: ref.Fault, seed: u64, special: bool) !bool {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try a.alloc(ref.Data, ls.len);
    const out = try a.alloc(ref.Data, ls.len);
    for (ls, data, out) |l, *d, *o| {
        const k = l.proj.k;
        const n = l.proj.n;
        var rx = std.Random.DefaultPrng.init(seed ^ (@as(u64, l.input) + 1) *% 0x9E37_79B9_7F4A_7C15);
        var rw = std.Random.DefaultPrng.init(seed ^ (@as(u64, l.proj.id) + 1) *% 0xC2B2_AE3D_27D4_EB4F);
        const x = try a.alloc(u16, l.rows * k);
        for (x) |*v| v.* = activation(rx.random(), special);
        const w = try a.alloc(u8, n * k);
        for (w) |*v| v.* = code(rw.random(), special);
        const s = try a.alloc(u8, n / 32 * (k / 32));
        for (s) |*v| v.* = scale(rw.random(), special);
        d.* = .{ .x = x, .w = w, .s = s, .y = try a.alloc(u32, l.rows * n) };
        o.* = d.*;
        o.y = try a.alloc(u32, l.rows * n);
    }
    var p = try funnel.plan(t.allocator, .{ .enabled = true, .launches = ls, .window_rows = cap });
    defer p.deinit(t.allocator);
    try covers(p, ls);
    ref.serial(ls, data);
    try ref.windows(a, p, ls, out, f);
    for (data, out) |d, o| if (!std.mem.eql(u32, d.y, o.y)) return false;
    return true;
}

fn activation(r: std.Random, special: bool) u16 {
    if (special) switch (r.uintLessThan(u8, 64)) {
        0 => return 0x8000,
        1 => return 0x0000,
        2 => return 0x7F80,
        3 => return 0xFF80,
        4 => return 0x7FC1,
        else => {},
    };
    const e: u16 = r.intRangeAtMost(u16, 118, 136);
    return (@as(u16, r.int(u1)) << 15) | (e << 7) | r.int(u7);
}

fn code(r: std.Random, special: bool) u8 {
    const c = r.int(u8);
    return if (!special and c & 0x7F == 0x7F) c - 1 else c;
}

fn scale(r: std.Random, special: bool) u8 {
    const edge = [_]u8{ 0, 1, 247, 248, 254, 255 };
    if (special and r.uintLessThan(u8, 4) == 0) return edge[r.uintLessThan(usize, edge.len)];
    return r.intRangeAtMost(u8, 120, 134);
}

/// Two projections with padded columns on inputs 0, 1 and 3, a third alone on input 2.
fn mixed(rows: u32, k: u32) [7]Launch {
    const pa: Proj = .{ .id = 10, .k = k, .n = 32 };
    const pb: Proj = .{ .id = 11, .k = k, .n = 96 };
    const pc: Proj = .{ .id = 12, .k = k, .n = 64 };
    return .{
        .{ .input = 0, .rows = rows, .proj = pb }, .{ .input = 0, .rows = rows, .proj = pa },
        .{ .input = 1, .rows = rows, .proj = pa }, .{ .input = 1, .rows = rows, .proj = pb },
        .{ .input = 2, .rows = rows, .proj = pc }, .{ .input = 3, .rows = rows, .proj = pb },
        .{ .input = 3, .rows = rows, .proj = pa },
    };
}

test "dsv41 shared nax funnel: members start on 64-column tiles and inputs stack in first-seen order" {
    const ls = mixed(4, 64);
    var p = try funnel.plan(t.allocator, .{ .enabled = true, .launches = &ls, .window_rows = 8 });
    defer p.deinit(t.allocator);
    const want = [_]funnel.Window{
        .{ .k = 64, .rows = 8, .cols = 192, .inputs = 2, .first = 0, .count = 4 },
        .{ .k = 64, .rows = 4, .cols = 192, .inputs = 1, .first = 4, .count = 2 },
        .{ .k = 64, .rows = 4, .cols = 64, .inputs = 1, .first = 6, .count = 1 },
    };
    try t.expectEqualSlices(funnel.Window, &want, p.windows);
    const at = [_][4]u32{ .{ 1, 0, 0, 0 }, .{ 0, 0, 0, 64 }, .{ 2, 0, 4, 0 }, .{ 3, 0, 4, 64 }, .{ 6, 1, 0, 0 }, .{ 5, 1, 0, 64 }, .{ 4, 2, 0, 0 } };
    for (p.members, at) |m, w| try t.expectEqual(funnel.Member{ .launch = w[0], .window = w[1], .row = w[2], .col = w[3] }, m);
}

test "dsv41 shared nax funnel: every window equals main's single rows bit for bit" {
    for ([_]u32{ 64, 256, 2560 }) |k| for (funnel.min_rows..funnel.max_rows + 1) |rows| for ([_]u32{ 8, 16 }) |cap| {
        const ls = mixed(@intCast(rows), k);
        try t.expect(try same(&ls, cap, .none, k * 131 + rows, false));
    };
    for ([_]u32{ 2, 8 }) |rows| {
        const pa: Proj = .{ .id = 3, .k = 9216, .n = 32 };
        const ls = [_]Launch{ .{ .input = 5, .rows = rows, .proj = pa }, .{ .input = 6, .rows = rows, .proj = pa } };
        try t.expectEqual(@as(u32, 32), ref.perTile(9216));
        try t.expect(try same(&ls, 16, .none, rows, false));
    }
}

test "dsv41 shared nax funnel: zeros, infinities, NaN codes and edge scales keep their bits" {
    for (funnel.min_rows..funnel.max_rows + 1) |rows| {
        const ls = mixed(@intCast(rows), 256);
        try t.expect(try same(&ls, 16, .none, 77 + rows, true));
    }
}

test "dsv41 shared nax funnel: planted controls differ" {
    const ls = mixed(4, 2560);
    for ([_]ref.Fault{ .scales_unmoved, .rows_shifted, .chain_carried, .nax_blocked }) |f| {
        try t.expect(!try same(&ls, 16, f, 5, false));
    }
}

/// Refuses any allocation over `cap` bytes and keeps the size it refused; the rest go to the testing allocator.
const Capped = struct {
    cap: usize,
    refused: usize = 0,
    fn allocator(c: *Capped) std.mem.Allocator {
        return .{ .ptr = c, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const c: *Capped = @ptrCast(@alignCast(ctx));
        if (len > c.cap) {
            c.refused = len;
            return null;
        }
        return t.allocator.rawAlloc(len, alignment, ra);
    }
    fn resize(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) bool {
        return t.allocator.rawResize(memory, alignment, len, ra);
    }
    fn remap(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
        return t.allocator.rawRemap(memory, alignment, len, ra);
    }
    fn free(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        t.allocator.rawFree(memory, alignment, ra);
    }
};

test "dsv41 shared nax funnel: a joined window past u32 weight elements counts them in usize" {
    // each launch alone stays under u32 weight elements; the window joining both passes it
    const k = funnel.max_k;
    const ls = [_]Launch{
        .{ .input = 0, .rows = 2, .proj = .{ .id = 0, .k = k, .n = 65536 } },
        .{ .input = 0, .rows = 2, .proj = .{ .id = 1, .k = k, .n = 65568 } },
    };
    for (ls) |l| try t.expect(@as(u64, l.proj.n) * k <= std.math.maxInt(u32));
    var p = try funnel.plan(t.allocator, .{ .enabled = true, .launches = &ls });
    defer p.deinit(t.allocator);
    try t.expectEqual(@as(usize, 1), p.windows.len);
    const win = p.windows[0];
    try t.expectEqual(@as(u32, 2), win.count);
    const need = @as(u64, win.cols) * win.k;
    try t.expect(need > std.math.maxInt(u32));
    var y: [0]u32 = .{};
    const data = [_]ref.Data{ .{ .x = &.{}, .w = &.{}, .s = &.{}, .y = &y }, .{ .x = &.{}, .w = &.{}, .s = &.{}, .y = &y } };
    var capped: Capped = .{ .cap = 64 << 20 };
    try t.expectError(error.OutOfMemory, ref.windows(capped.allocator(), p, &ls, &data, .none));
    try t.expectEqual(need, capped.refused);
}
