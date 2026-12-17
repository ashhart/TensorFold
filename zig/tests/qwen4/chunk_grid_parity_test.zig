//! Chunk-grid schedules through the actual DeltaNet and QSA prompt bodies: one pass's bits at every schedule.
const std = @import("std");
const grid = @import("../../src/families/qwen4/chunk_grid.zig");
const gdn = @import("gdn_fast_cut_test.zig");
const qsa = @import("../../src/families/qwen4/qsa_attn_contract.zig");

extern fn tf_q4_qsa_attn_cpu(c_int, [*]const [*]const u8, [*]f32, [*]f32, [*]u16, c_int, c_int, c_uint) void;

/// A schedule as the adapter runs it: forward sizes from `start` (rows before it ran as one earlier pass).
const Plan = struct { tile: usize, start: usize = 0, cap: usize = 0, marks: []const u32 = &.{} };

fn sizes(a: std.mem.Allocator, p: Plan, rows: usize) ![]usize {
    const ends = try grid.schedule(a, p.tile, p.start, rows, p.cap, p.marks);
    defer a.free(ends);
    const out = try a.alloc(usize, ends.len + @intFromBool(p.start > 0));
    var at: usize = 0;
    if (p.start > 0) {
        out[0] = p.start;
        at = p.start;
    }
    for (ends, out[@intFromBool(p.start > 0)..]) |e, *n| {
        n.* = e - at;
        at = e;
    }
    return out;
}

const base: gdn.Args = .{ .nk = gdn.nk, .nv = gdn.nv, .rows = 0, .is_sigmoid = 0, .norm_round = 1, .conv_round = 0, .eps = 1e-6, .last_only = 1, .state_stride = 0 };

/// The schedules a prompt of `rows` meets: caps 256 to 2048, resumes, marks and the tile itself.
fn plans(tile: usize) [8]Plan {
    return .{
        .{ .tile = tile },              .{ .tile = tile, .cap = 256 },                .{ .tile = tile, .cap = 512 },
        .{ .tile = tile, .cap = 1024 }, .{ .tile = tile, .cap = 2048 },               .{ .tile = tile, .start = 333 },
        .{ .tile = tile, .start = 1 },  .{ .tile = tile, .marks = &.{ 1500, 3072 } },
    };
}

/// A fixed-order head over a row: the logits a deterministic projection reads from it, in bf16.
fn head(x: []const u16, out: []u16) void {
    for (out, 0..) |*o, v| {
        var acc: f32 = 0;
        for (x, 0..) |b, i| {
            const w: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((v * 31 + i * 17) % 61)) - 30)) / 64.0;
            acc += @as(f32, @bitCast(@as(u32, b) << 16)) * w;
        }
        o.* = @intCast((@as(u32, @bitCast(acc)) + 0x7fff + ((@as(u32, @bitCast(acc)) >> 16) & 1)) >> 16);
    }
}

fn expectGdn(a: std.mem.Allocator, rows: usize, tile: usize, seed: u64) !void {
    const in = try gdn.Inputs.make(a, rows, seed);
    defer in.deinit(a);
    const whole = try gdn.run(a, in, &.{rows}, base, .exact);
    defer whole.deinit(a);
    try std.testing.expect(std.mem.indexOfNone(u16, whole.out, &.{0}) != null);
    var one: [64]u16 = undefined;
    head(whole.out[(rows - 1) * gdn.nv * gdn.dv ..], &one);
    for (plans(tile)) |p| {
        const cut = try sizes(a, p, rows);
        defer a.free(cut);
        try std.testing.expect(std.mem.max(usize, cut) <= @max(tile, p.start)); // bounded by the tile
        const got = try gdn.run(a, in, cut, base, .exact);
        defer got.deinit(a);
        if (!gdn.same(whole, got)) std.debug.print("chunk grid GDN mismatch rows {d} plan {any}\n", .{ rows, p });
        try std.testing.expect(gdn.same(whole, got));
        var logits: [64]u16 = undefined;
        head(got.out[(rows - 1) * gdn.nv * gdn.dv ..], &logits);
        try std.testing.expectEqualSlices(u16, &one, &logits);
    }
}

test "Qwen4 chunk grid: actual DeltaNet steps give one pass's outputs, state and logits under every grid schedule" {
    try expectGdn(std.testing.allocator, 4099, 2048, 0xc61);
    try expectGdn(std.testing.allocator, 4099, 1024, 0xc62);
}

test "Qwen4 chunk grid: a grid schedule with a state carry rounded to bf16 is caught" {
    const a = std.testing.allocator;
    const in = try gdn.Inputs.make(a, 600, 0xc63);
    defer in.deinit(a);
    const whole = try gdn.run(a, in, &.{600}, base, .exact);
    defer whole.deinit(a);
    const cut = try sizes(a, .{ .tile = 256 }, 600);
    defer a.free(cut);
    const rounded = try gdn.run(a, in, cut, base, .bf16_state);
    defer rounded.deinit(a);
    try std.testing.expect(!gdn.same(whole, rounded));
}

test "Qwen4 chunk grid long: 64K-row DeltaNet prompts give one pass's bits under 8K-tile grid schedules" {
    try expectGdn(std.testing.allocator, 65536 + 33, 8192, 0xc64);
}

/// A prompt of `rows` rows after `first` cached positions; rows past `sparse_from` read `selected` chosen keys.
const Attn = struct {
    const first = 40;
    const rows = 200;
    const keys = first + rows;
    const sparse_from = 150;
    const selected = 96;
    q: []u16,
    k: []u16,
    v: []u16,
    ids: []i32,
    nk: []i32,
    spr: []i32,

    fn make(a: std.mem.Allocator) !Attn {
        var random = std.Random.DefaultPrng.init(0xa77);
        const r = random.random();
        const x: Attn = .{
            .q = try a.alloc(u16, rows * qsa.heads * qsa.width),
            .k = try a.alloc(u16, 2 * keys * qsa.kv * qsa.width),
            .v = try a.alloc(u16, 2 * keys * qsa.kv * qsa.width),
            .ids = try a.alloc(i32, rows * keys),
            .nk = try a.alloc(i32, rows),
            .spr = try a.alloc(i32, rows),
        };
        inline for (.{ x.q, x.k, x.v }) |s| for (s) |*e| {
            const f = r.float(f32) * 2 - 1;
            e.* = @intCast((@as(u32, @bitCast(f)) + 0x7fff + ((@as(u32, @bitCast(f)) >> 16) & 1)) >> 16);
        };
        for (0..rows) |row| {
            const sparse = row >= sparse_from;
            x.spr[row] = @intFromBool(sparse);
            x.nk[row] = if (sparse) selected else @intCast(first + row + 1);
            for (0..keys) |j| x.ids[row * keys + j] = @intCast((j * 11 + row) % (first + row + 1));
        }
        return x;
    }

    fn deinit(x: Attn, a: std.mem.Allocator) void {
        inline for (.{ x.q, x.k, x.v }) |s| a.free(s);
        inline for (.{ x.ids, x.nk, x.spr }) |s| a.free(s);
    }

    /// Every row's gated output, the rows run in forwards of `cut` rows.
    fn run(x: Attn, a: std.mem.Allocator, cut: []const usize) ![]u16 {
        const out = try a.alloc(u16, rows * qsa.heads * qsa.width);
        @memset(out, 0);
        var r0: usize = 0;
        for (cut) |n| {
            const po = try a.alloc(f32, n * qsa.heads * 16 * qsa.width);
            defer a.free(po);
            const pm = try a.alloc(f32, n * qsa.heads * 16 * 2);
            defer a.free(pm);
            const in = [_][*]const u8{
                std.mem.sliceAsBytes(x.q[r0 * qsa.heads * qsa.width ..]).ptr, std.mem.sliceAsBytes(x.k).ptr,
                std.mem.sliceAsBytes(x.v).ptr,                                std.mem.sliceAsBytes(x.ids[r0 * keys ..]).ptr,
                std.mem.sliceAsBytes(x.nk[r0..]).ptr,                         std.mem.sliceAsBytes(x.spr[r0..]).ptr,
            };
            tf_q4_qsa_attn_cpu(0, &in, po.ptr, pm.ptr, out[r0 * qsa.heads * qsa.width ..].ptr, @intCast(n), keys, 0);
            r0 += n;
        }
        std.debug.assert(r0 == rows);
        return out;
    }
};

test "Qwen4 chunk grid: actual QSA parts and merge give one pass's rows and logits under every grid schedule" {
    const a = std.testing.allocator;
    const x = try Attn.make(a);
    defer x.deinit(a);
    const whole = try x.run(a, &.{Attn.rows});
    defer a.free(whole);
    try std.testing.expect(std.mem.indexOfNone(u16, whole, &.{0}) != null);
    const last = (Attn.rows - 1) * qsa.heads * qsa.width;
    var one: [64]u16 = undefined;
    head(whole[last..], &one);
    // absolute positions: the prompt starts after `first` cached rows; caps of 16 to 64 rows, resumes and marks
    const schedules = [_]Plan{
        .{ .tile = 128, .start = Attn.first },            .{ .tile = 64, .start = Attn.first },     .{ .tile = 128, .start = Attn.first, .cap = 16 },
        .{ .tile = 128, .start = Attn.first, .cap = 48 }, .{ .tile = 16, .start = Attn.first + 7 }, .{ .tile = 128, .start = Attn.first, .marks = &.{ 101, 177 } },
    };
    for (schedules) |p| {
        const full = try sizes(a, p, Attn.first + Attn.rows);
        defer a.free(full);
        // the cached rows are not this prompt's: drop them, and fold a resume's own rows into its first forward
        var cut: std.ArrayList(usize) = .empty;
        defer cut.deinit(a);
        var at: usize = 0;
        for (full) |n| {
            const lo = @max(at, Attn.first);
            at += n;
            if (at > lo) try cut.append(a, at - lo);
        }
        const got = try x.run(a, cut.items);
        defer a.free(got);
        if (!std.mem.eql(u16, whole, got)) std.debug.print("chunk grid QSA mismatch {any}\n", .{p});
        try std.testing.expectEqualSlices(u16, whole, got);
        var logits: [64]u16 = undefined;
        head(got[last..], &logits);
        try std.testing.expectEqualSlices(u16, &one, &logits);
    }
}
