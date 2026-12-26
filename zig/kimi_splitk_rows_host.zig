//! K3's scalar split-K row kernels modelled lane by lane: each row block gives the canon's bits; faults fail.
const std = @import("std");
const row_blocks = @import("src/families/kimi_k3/row_blocks.zig");
const source = @import("kimi_splitk_rows_source.zig");

const K = 512;
const ks = K / 8;
const steps = ks / 8;
const blocks = K / 8;
/// Two output groups of four lanes-of-eight; outputs 6 and 7 are dead lanes that must write nothing.
const N = 6;
const groups = (N + 3) / 4;
const R = 31;
const beta: f32 = 1.75;
const lin: f32 = 2.5;

/// Kernel faults: another slice combine, an order set by the schedule, a dirty pass, a deeper split, a skew.
const Fault = enum { none, linear, swapped_tree, arrival, carry, deep_split, skew };
const Kind = enum { bf16, f32, glu };

/// Activations and weights as bf16 bits; `wi` and `ui` are the slice-interleaved copies the kernels read.
const Data = struct {
    x: [R * K]u16,
    w: [N * K]u16,
    u: [N * K]u16,
    wi: [N * K]u16,
    ui: [N * K]u16,

    fn init(d: *Data, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        for (&d.x) |*v| v.* = wide(rnd);
        for (&d.w) |*v| v.* = wide(rnd);
        for (&d.u) |*v| v.* = wide(rnd);
        interleave(&d.w, &d.wi);
        interleave(&d.u, &d.ui);
    }
};

/// One run: output bits by (row, output), writes of each, and weight blocks read per (output, lane).
const Run = struct {
    y: [R * N]u32 = @splat(0),
    writes: [R * N]u8 = @splat(0),
    reads: [N * 8]u32 = @splat(0),
};

/// A random bf16 of either sign between 2^-24 and 2^8, so a changed order shows in the low bits.
fn wide(rnd: std.Random) u16 {
    const exp: u16 = rnd.intRangeAtMost(u16, 103, 135);
    return (@as(u16, rnd.int(u1)) << 15) | (exp << 7) | rnd.int(u7);
}

fn f32Of(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// f32 to bf16, round to nearest even (no NaNs reach it here).
fn bf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

/// k3_interleave: row block t * 8 + s holds slice s's elements 8t..8t+7.
fn interleave(src: []const u16, dst: []u16) void {
    for (0..N) |n| for (0..blocks) |b| {
        const t = b / 8;
        const s = b % 8;
        const from = s * (blocks / 8) + t;
        @memcpy(dst[(n * blocks + b) * 8 ..][0..8], src[(n * blocks + from) * 8 ..][0..8]);
    };
}

/// k3_block: one row's eight products onto acc, in k order.
fn block(acc: f32, x: []const u16, w: []const u16) f32 {
    var a = acc;
    for (0..8) |j| a = @mulAdd(f32, f32Of(x[j]), f32Of(w[j]), a);
    return a;
}

/// The canon's combine of a row's eight slice chains: ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7)).
fn canonTree(c: [8]f32) f32 {
    return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));
}

/// The lanes' xor butterfly (each lane adds its partner's value from before the step); returns every lane.
fn butterfly(c: [8]f32, masks: [3]u3) [8]f32 {
    var v = c;
    for (masks) |m| {
        const before = v;
        for (0..8) |l| v[l] = before[l] + before[l ^ m];
    }
    return v;
}

/// The eight lanes' chains reduced as `fault` says; `turn` is when this output's lanes came round in the schedule.
fn reduce(c: [8]f32, fault: Fault, turn: usize) f32 {
    switch (fault) {
        .linear => {
            var s: f32 = 0;
            for (c) |v| s += v;
            return s;
        },
        .swapped_tree => return butterfly(c, .{ 4, 2, 1 })[0],
        .arrival => {
            var p: [8]f32 = undefined;
            for (0..8) |i| p[i] = c[(i + turn) % 8];
            return canonTree(p);
        },
        else => return butterfly(c, .{ 1, 2, 4 })[0],
    }
}

/// The canon for row r and weight row n: slice s is one fma chain over elements s*ks.. in k order, then the tree.
fn canon(x: []const u16, w: []const u16, r: usize, n: usize) f32 {
    var c: [8]f32 = undefined;
    for (0..8) |s| {
        c[s] = 0;
        for (s * ks..(s + 1) * ks) |k| c[s] = @mulAdd(f32, f32Of(x[r * K + k]), f32Of(w[n * K + k]), c[s]);
    }
    return canonTree(c);
}

fn situ(g: f32, u: f32) f32 {
    return beta * std.math.tanh(g / beta) * (1.0 / (1.0 + @exp(-g))) * (lin * std.math.tanh(u / lin));
}

/// The bits the kernels must store for (r, n): the canon rounded to bf16, kept fp32, or through the GLU.
fn want(d: *const Data, kind: Kind, r: usize, n: usize) u32 {
    return switch (kind) {
        .bf16 => bf16(canon(&d.x, &d.w, r, n)),
        .f32 => @bitCast(canon(&d.x, &d.w, r, n)),
        .glu => bf16(situ(f32Of(bf16(canon(&d.x, &d.w, r, n))), f32Of(bf16(canon(&d.x, &d.u, r, n))))),
    };
}

/// A slice's chain for one lane and row block, as k3_rows and k3_glu run it (deep_split: two half chains summed).
fn lanes(d: *const Data, wi: []const u16, row: usize, r0: usize, rows: usize, rb: usize, fault: Fault, acc: *[8][16]f32, run: ?*Run, n: usize) void {
    var half: [8][16]f32 = @splat(@splat(0));
    for (0..steps) |t| for (0..8) |s| {
        const wq = wi[(row * blocks + 8 * t + s) * 8 ..][0..8];
        if (run) |q| q.reads[n * 8 + s] += 1;
        const xs = if (fault == .skew) (s + 1) % 8 else s;
        for (0..rb) |r| {
            if (r0 + r >= rows) break;
            const xq = d.x[(r0 + r) * K + xs * ks + 8 * t ..][0..8];
            if (fault == .deep_split and t >= steps / 2) half[s][r] = block(half[s][r], xq, wq) else acc[s][r] = block(acc[s][r], xq, wq);
        }
    };
    if (fault == .deep_split) for (0..8) |s| for (0..rb) |r| {
        acc[s][r] += half[s][r];
    };
}

fn column(acc: *const [8][16]f32, r: usize) [8]f32 {
    var c: [8]f32 = undefined;
    for (0..8) |s| c[s] = acc[s][r];
    return c;
}

/// k3_rows or k3_glu over `rows` rows in blocks of `rb`; output groups run in schedule order (reversed when odd).
fn kernel(d: *const Data, kind: Kind, rows: usize, rb: usize, fault: Fault, schedule: usize, run: *Run) void {
    for (0..groups) |gi| {
        const g = if (schedule % 2 == 1) groups - 1 - gi else gi;
        for (0..4) |o| {
            const n = g * 4 + o;
            const live = n < N;
            const row = if (live) n else 0;
            const turn = schedule + gi * 4 + o;
            var ag: [8][16]f32 = @splat(@splat(0));
            var au: [8][16]f32 = @splat(@splat(0));
            var r0: usize = 0;
            while (r0 < rows) : (r0 += rb) {
                if (fault != .carry or r0 == 0) {
                    ag = @splat(@splat(0));
                    au = @splat(@splat(0));
                }
                lanes(d, &d.wi, row, r0, rows, rb, fault, &ag, if (live) run else null, n);
                if (kind == .glu) lanes(d, &d.ui, row, r0, rows, rb, fault, &au, null, n);
                for (0..rb) |r| {
                    if (!live or r0 + r >= rows) continue;
                    const v = reduce(column(&ag, r), fault, turn);
                    const at = (r0 + r) * N + n;
                    run.writes[at] += 1;
                    run.y[at] = switch (kind) {
                        .bf16 => bf16(v),
                        .f32 => @bitCast(v),
                        .glu => bf16(situ(f32Of(bf16(v)), f32Of(bf16(reduce(column(&au, r), fault, turn))))),
                    };
                }
            }
        }
    }
}

/// Outputs of `kind` over `rows` rows in blocks of `rb` that differ from the canon's bits.
fn mismatches(d: *const Data, kind: Kind, rows: usize, rb: usize, fault: Fault, schedule: usize) !usize {
    var run: Run = .{};
    kernel(d, kind, rows, rb, fault, schedule, &run);
    var bad: usize = 0;
    for (0..rows) |r| for (0..N) |n| {
        try std.testing.expectEqual(@as(u8, 1), run.writes[r * N + n]);
        if (run.y[r * N + n] != want(d, kind, r, n)) bad += 1;
    };
    for (rows * N..R * N) |i| try std.testing.expectEqual(@as(u8, 0), run.writes[i]);
    return bad;
}

/// Each window of 1 to 16 rows makes one pass over the weights under `table`'s blocks.
fn checkWindow(table: []const u32) !void {
    for (1..17) |rows| {
        var rb = table[table.len - 1];
        for (table) |b| if (rows <= b) {
            rb = b;
            break;
        };
        if ((rows + rb - 1) / rb != 1) return error.WeightsReadTwice;
    }
}

fn testData(seed: u64) !*Data {
    const d = try std.testing.allocator.create(Data);
    d.init(seed);
    return d;
}

test "every row block and the live choice give the canon's bits, bf16, fp32 and GLU" {
    const d = try testData(0x6b33);
    defer std.testing.allocator.destroy(d);
    for (1..R + 1) |rows| for ([_]Kind{ .bf16, .f32, .glu }) |kind| {
        for (row_blocks.sizes) |rb| try std.testing.expectEqual(@as(usize, 0), try mismatches(d, kind, rows, rb, .none, 0));
        const live = row_blocks.sizes[row_blocks.index(@intCast(rows))];
        try std.testing.expectEqual(@as(usize, 0), try mismatches(d, kind, rows, live, .none, 1));
    };
}

test "every lane of the butterfly and the MMA path's partial tree agree bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x5a17);
    for (0..4096) |_| {
        var c: [8]f32 = undefined;
        for (&c) |*v| v.* = f32Of(wide(prng.random())) * f32Of(wide(prng.random()));
        const lanes_out = butterfly(c, .{ 1, 2, 4 });
        const want_bits: u32 = @bitCast(canonTree(c));
        for (lanes_out) |v| try std.testing.expectEqual(want_bits, @as(u32, @bitCast(v)));
    }
}

test "a verify window of 9 to 15 rows now reads each weight block once" {
    const d = try testData(0x77);
    defer std.testing.allocator.destroy(d);
    try checkWindow(&row_blocks.sizes);
    try std.testing.expectError(error.WeightsReadTwice, checkWindow(&.{ 1, 2, 4, 8 }));
    for (1..R + 1) |rows| {
        var run: Run = .{};
        const rb = row_blocks.sizes[row_blocks.index(@intCast(rows))];
        kernel(d, .f32, rows, rb, .none, 0, &run);
        for (run.reads) |n| try std.testing.expectEqual(steps * row_blocks.passes(@intCast(rows)), n);
        if (rows <= 16) try std.testing.expectEqual(@as(u32, 1), row_blocks.passes(@intCast(rows)));
    }
    var old: Run = .{};
    kernel(d, .f32, 12, 8, .none, 0, &old);
    try std.testing.expectEqual(@as(u32, 2 * steps), old.reads[0]);
}

test "the bits do not depend on the schedule; a schedule-ordered combine does" {
    const d = try testData(0x51);
    defer std.testing.allocator.destroy(d);
    var a: Run = .{};
    var b: Run = .{};
    kernel(d, .f32, 13, 16, .none, 0, &a);
    kernel(d, .f32, 13, 16, .none, 3, &b);
    try std.testing.expectEqualSlices(u32, &a.y, &b.y);
    var fa: Run = .{};
    var fb: Run = .{};
    kernel(d, .f32, 13, 16, .arrival, 0, &fa);
    kernel(d, .f32, 13, 16, .arrival, 3, &fb);
    try std.testing.expect(!std.mem.eql(u32, &fa.y, &fb.y));
}

test "planted faults fail red: combine order, schedule order, dirty pass, deeper split, skewed slices" {
    const d = try testData(0x3a);
    defer std.testing.allocator.destroy(d);
    var red: usize = 0;
    for ([_]Fault{ .linear, .swapped_tree, .arrival, .carry, .deep_split, .skew }) |fault| {
        var bad: usize = 0;
        for ([_]usize{ 1, 9, 15, 23, 31 }) |rows| for ([_]Kind{ .f32, .glu }) |kind| {
            bad += try mismatches(d, kind, rows, row_blocks.sizes[row_blocks.index(@intCast(rows))], fault, 1);
        };
        if (bad == 0) std.debug.print("fault {s} was not caught\n", .{@tagName(fault)});
        try std.testing.expect(bad > 0);
        red += 1;
    }
    try std.testing.expectEqual(@as(usize, 6), red);
}

test "fixed bits of the helpers" {
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(@bitCast(@as(u32, 0x3F808000))));
    try std.testing.expectEqual(@as(u16, 0x3F82), bf16(@bitCast(@as(u32, 0x3F818000))));
    var src: [N * K]u16 = undefined;
    for (&src, 0..) |*v, i| v.* = @intCast(i % 65536);
    var dst: [N * K]u16 = undefined;
    interleave(&src, &dst);
    try std.testing.expectEqual(src[ks + 8], dst[(8 + 1) * 8]);
    try std.testing.expectEqual(src[7 * ks], dst[7 * 8]);
}

test {
    _ = row_blocks;
    _ = source;
}
