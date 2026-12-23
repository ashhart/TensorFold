//! rot_combpost against rot_combine then glue hc_post: the real Metal bodies on host threads, every output bit.
const std = @import("std");
const builtin = @import("builtin");
const fast = @import("exl3_proj").exl3_fast;
const t = std.testing;

const Case = extern struct {
    rows: u32,
    n: u32,
    picks: u32,
    experts: u32,
    has_shared: u32,
    pad: u32 = 0,
    sums: [*]const f32,
    shared_down: [*]const u16,
    route_ids: [*]const u32,
    sv: [*]const u16,
    bias: [*]const u16,
    sv_signs: [*]const u32,
    has_bias: [*]const u32,
    res: [*]const u16,
    post: [*]const f32,
    comb: [*]const f32,
    y: [*]u16,
    out: [*]u16,
};

extern fn tf_combpost_base_off(c: *const Case) void;
extern fn tf_combpost_base_on(c: *const Case) void;
extern fn tf_combpost_fused_off(c: *const Case, control: c_int) void;
extern fn tf_combpost_fused_on(c: *const Case, control: c_int) void;

const experts = 12;

/// Input classes: wide normals, subnormals, zeros, overflow and, when `wild`, infinities and NaN payloads.
fn special(r: std.Random, wild: bool) f32 {
    const sign: u32 = if (r.boolean()) 0x8000_0000 else 0;
    const class = r.uintLessThan(u32, 20);
    const bits: u32 = switch (if (!wild and (class == 2 or class == 3)) 8 else class) {
        0 => r.uintLessThan(u32, 0x80_0000),
        1 => 0,
        2 => 0x7f80_0000,
        3 => 0x7f80_0000 | (r.uintLessThan(u32, 0x7f_ffff) + 1),
        4, 5 => (r.intRangeAtMost(u32, 230, 254) << 23) | r.uintLessThan(u32, 0x80_0000),
        6 => (r.intRangeAtMost(u32, 1, 20) << 23) | r.uintLessThan(u32, 0x80_0000),
        7 => (r.intRangeAtMost(u32, 100, 150) << 23) | 0x8000,
        else => (r.intRangeAtMost(u32, 107, 147) << 23) | r.uintLessThan(u32, 0x80_0000),
    };
    return @bitCast(sign | bits);
}

fn bf(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

const Shape = struct { rows: u32, n: u32, picks: u32, has_shared: u32, kind: enum { random, cancel, ties } = .random };

const Data = struct {
    sums: []f32,
    shared: []u16,
    ids: []u32,
    sv: []u16,
    bias: []u16,
    signs: [experts]u32,
    has_bias: [experts]u32,
    res: []u16,
    post: []f32,
    comb: []f32,

    fn init(a: std.mem.Allocator, s: Shape, seed: u64, wild: bool) !Data {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var d: Data = .{
            .sums = try a.alloc(f32, s.rows * s.picks * s.n),
            .shared = try a.alloc(u16, s.rows * s.n),
            .ids = try a.alloc(u32, s.rows * s.picks),
            .sv = try a.alloc(u16, experts * s.n),
            .bias = try a.alloc(u16, experts * s.n),
            .signs = undefined,
            .has_bias = undefined,
            .res = try a.alloc(u16, s.rows * 4 * s.n),
            .post = try a.alloc(f32, s.rows * 4),
            .comb = try a.alloc(f32, s.rows * 16),
        };
        for (d.sums) |*v| v.* = special(r, wild);
        for (d.shared) |*v| v.* = bf(special(r, wild));
        for (d.sv) |*v| v.* = if (r.uintLessThan(u32, 8) == 0) r.int(u16) else @bitCast(@as(f16, @floatCast(r.float(f32) * 2 - 1)));
        for (d.bias) |*v| v.* = r.int(u16);
        for (&d.signs, &d.has_bias) |*g, *h| {
            g.* = @intFromBool(r.boolean());
            h.* = @intFromBool(r.boolean());
        }
        for (d.ids, 0..) |*v, i| v.* = if (i % 23 == 11) experts + 3 else r.uintLessThan(u32, experts);
        for (d.res) |*v| v.* = bf(special(r, wild));
        for (d.post) |*v| v.* = special(r, wild);
        for (d.comb) |*v| v.* = special(r, wild);
        switch (s.kind) {
            .random => {},
            .cancel => {
                // slot order X, small, -X against expert order X, -X, small: only the sorted order keeps `small`
                for (0..s.rows) |row| {
                    d.ids[row * s.picks ..][0..3].* = .{ 1, 9, 4 };
                    for (0..s.n) |col| {
                        const big = (r.float(f32) + 1) * 0x1p20;
                        d.sums[(row * s.picks + 0) * s.n + col] = big;
                        d.sums[(row * s.picks + 1) * s.n + col] = r.float(f32) * 0x1p-3;
                        d.sums[(row * s.picks + 2) * s.n + col] = -big;
                    }
                }
                for (0..s.rows) |row| for (3..s.picks) |p| @memset(d.sums[(row * s.picks + p) * s.n ..][0..s.n], 0);
                for ([_]usize{ 1, 4 }) |e| {
                    @memcpy(d.sv[e * s.n ..][0..s.n], d.sv[0..s.n]);
                    d.signs[e] = d.signs[0];
                    d.has_bias[e] = 0;
                }
            },
            .ties => {
                // zero sums, comb rows e_k: every stream is shared + res, half an ulp apart, so each output ties
                @memset(d.sums, 0);
                for (d.sv) |*v| v.* = 0x3c00;
                @memset(&d.has_bias, 0);
                for (d.ids) |*v| v.* = r.uintLessThan(u32, experts);
                for (0..s.rows) |row| {
                    for (0..4) |k| d.post[row * 4 + k] = 1;
                    for (0..16) |j| d.comb[row * 16 + j] = if (j == 0) 1 else 0;
                    for (0..s.n) |col| {
                        const e: u32 = r.intRangeAtMost(u32, 100, 150);
                        d.shared[row * s.n + col] = @truncate((e << 7) | r.uintLessThan(u32, 128));
                        const half_ulp: u32 = (e - 8) << 23;
                        for (0..4) |k| d.res[row * 4 * s.n + k * s.n + col] = bf(@bitCast(half_ulp));
                    }
                }
            },
        }
        return d;
    }

    fn deinit(d: *Data, a: std.mem.Allocator) void {
        inline for (.{ d.sums, d.shared, d.ids, d.sv, d.bias, d.res, d.post, d.comb }) |s| a.free(s);
    }

    fn case(d: *const Data, s: Shape, y: []u16, out: []u16) Case {
        return .{ .rows = s.rows, .n = s.n, .picks = s.picks, .experts = experts, .has_shared = s.has_shared, .sums = d.sums.ptr, .shared_down = d.shared.ptr, .route_ids = d.ids.ptr, .sv = d.sv.ptr, .bias = d.bias.ptr, .sv_signs = &d.signs, .has_bias = &d.has_bias, .res = d.res.ptr, .post = d.post.ptr, .comb = d.comb.ptr, .y = y.ptr, .out = out.ptr };
    }
};

/// Outputs of one launch order: the combine's bf16 row (`y`, past its end left at 0xAAAA) and the four streams.
const Outputs = struct {
    y: []u16,
    out: []u16,

    fn init(a: std.mem.Allocator, s: Shape) !Outputs {
        const o: Outputs = .{ .y = try a.alloc(u16, s.rows * s.n + 64), .out = try a.alloc(u16, s.rows * 4 * s.n + 64) };
        @memset(o.y, 0xaaaa);
        @memset(o.out, 0xaaaa);
        return o;
    }
};

const shapes = [_]Shape{
    .{ .rows = 1, .n = 128, .picks = 1, .has_shared = 1 },
    .{ .rows = 1, .n = 256, .picks = 6, .has_shared = 1 },
    .{ .rows = 2, .n = 128, .picks = 8, .has_shared = 0 },
    .{ .rows = 3, .n = 256, .picks = 6, .has_shared = 1 },
    .{ .rows = 2, .n = 384, .picks = 3, .has_shared = 0 },
    .{ .rows = 1, .n = 128, .picks = 6, .has_shared = 1, .kind = .cancel },
    .{ .rows = 2, .n = 256, .picks = 3, .has_shared = 0, .kind = .cancel },
    .{ .rows = 2, .n = 256, .picks = 6, .has_shared = 1, .kind = .ties },
};

const Seen = struct { cases: usize = 0, outputs: usize = 0, nan: usize = 0, ties: usize = 0, controls: [4][2]usize = @splat(@splat(0)) };

fn run(a: std.mem.Allocator, seen: *Seen, s: Shape, seed: u64, wild: bool) !void {
    var d = try Data.init(a, s, seed, wild);
    defer d.deinit(a);
    var all: [10]Outputs = undefined;
    for (&all) |*o| o.* = try Outputs.init(a, s);
    defer for (all) |o| {
        a.free(o.y);
        a.free(o.out);
    };
    tf_combpost_base_off(&d.case(s, all[0].y, all[0].out));
    tf_combpost_base_on(&d.case(s, all[1].y, all[1].out));
    for (0..4) |c| {
        tf_combpost_fused_off(&d.case(s, all[2 + 2 * c].y, all[2 + 2 * c].out), @intCast(c));
        tf_combpost_fused_on(&d.case(s, all[3 + 2 * c].y, all[3 + 2 * c].out), @intCast(c));
    }
    for (0..2) |mode| {
        try t.expectEqualSlices(u16, all[mode].y, all[2 + mode].y);
        try t.expectEqualSlices(u16, all[mode].out, all[2 + mode].out);
        for (1..4) |c| {
            const o = all[2 + 2 * c + mode];
            if (!std.mem.eql(u16, all[mode].y, o.y) or !std.mem.eql(u16, all[mode].out, o.out)) seen.controls[c][mode] += 1;
        }
    }
    seen.cases += 1;
    seen.outputs += s.rows * 4 * s.n;
    for (all[0].out[0 .. s.rows * 4 * s.n]) |v| seen.nan += @intFromBool(v & 0x7fff > 0x7f80);
    if (s.kind == .ties) for (d.shared, 0..) |sh, i| {
        const row = i / s.n;
        const col = i % s.n;
        seen.ties += @intFromBool(all[0].out[row * 4 * s.n + col] == (sh +% (sh & 1)));
    };
}

test "EXL3 combpost: one launch writes the same combine and hc_post bits as the two, under both contraction modes" {
    var seen: Seen = .{};
    for (shapes, 0..) |s, i| for (0..3) |rep| try run(t.allocator, &seen, s, 0x5eed_0000 + i * 16 + rep, rep == 0);
    try t.expectEqual(shapes.len * 3, seen.cases);
    try t.expect(seen.nan > 0 and seen.nan * 2 < seen.outputs);
    try t.expectEqual(@as(usize, 2 * 256 * 3), seen.ties);
    // planted controls: a regrouped stream sum and the slot order in place of expert order are both seen
    for ([_]usize{ 2, 3 }) |c| for (0..2) |mode| try t.expect(seen.controls[c][mode] > 0);
    try t.expectEqual(@as(usize, 0), seen.controls[1][0]);
    const fma = builtin.cpu.arch == .aarch64 or (builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .fma));
    if (fma) try t.expect(seen.controls[1][1] > 0);
}

const Mock = struct {
    pipeline: usize = 0,
    slots: [10]usize = @splat(0),
    values: usize = 0,
    grid: [2]usize = .{ 0, 0 },
    threads: usize = 0,
    dispatches: usize = 0,
    barriers: usize = 0,

    pub fn setPipeline(m: *Mock, p: anytype) void {
        m.pipeline = @intFromPtr(p.id);
    }
    pub fn setBuffer(m: *Mock, b: anytype, off: usize, index: usize) void {
        m.slots[index] = @intFromPtr(b.id) + off;
    }
    pub fn setValue(m: *Mock, v: anytype, index: usize) void {
        if (index == 5 and @sizeOf(@TypeOf(v)) == 32) m.values += 1;
    }
    pub fn dispatchGroups(m: *Mock, grid: anytype, tg: anytype) void {
        m.grid = .{ grid.width, grid.height };
        m.threads = tg.width;
        m.dispatches += 1;
    }
    pub fn barrier(m: *Mock) void {
        m.barriers += 1;
    }
};

test "EXL3 combpost: the encoder binds rot_combine's slots and the four hc_post views in one launch, no barrier" {
    const View = @FieldType(fast.encode.HcPost, "res");
    const Buffer = @FieldType(View, "buffer");
    var p: fast.Pipelines = undefined;
    p.rot_combpost = .{ .id = @ptrFromInt(0x7000) };
    const v = struct {
        fn of(tag: usize) View {
            return .{ .buffer = Buffer{ .id = @ptrFromInt(tag * 0x1000) }, .offset = tag };
        }
    }.of;
    for ([_]u32{ 1, 6, 8 }) |picks| {
        var m: Mock = .{};
        const hc: fast.encode.HcPost = .{ .res = v(6), .post = v(7), .comb = v(8), .out = v(9) };
        fast.encode.encodeRotCombPost(&p, &m, v(1), v(2), v(3), v(4), v(5), hc, .{ .rows = 3, .n = 5120, .picks = picks, .experts = 384, .shared_stride = 5120, .y_stride = 5120, .has_shared = 1, .reserved = 0 });
        try t.expectEqual(@as(usize, 0x7000), m.pipeline);
        for (0..10) |i| try t.expectEqual(if (i == 5) 0 else (i + @intFromBool(i < 5)) * 0x1001, m.slots[i]);
        try t.expectEqual(@as(usize, 1), m.values);
        try t.expectEqual([2]usize{ 40, 3 }, m.grid);
        try t.expectEqual(@as(usize, 32) * @min(picks, 8), m.threads);
        try t.expectEqual(@as(usize, 1), m.dispatches);
        try t.expectEqual(@as(usize, 0), m.barriers);
    }
}

fn read(name: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(t.io, name, t.allocator, .limited(1 << 20));
}

test "EXL3 combpost: the fused combine is rot_combine's text up to its tail and its hc_post is never contracted" {
    const s = try read("zig/kernels/metal/core/exl3_fast_epilogue.metal");
    defer t.allocator.free(s);
    const head = "  const uint row = tg.y;\n";
    const tail = "  const ulong y_base = ulong(row) * d.y_stride + base + lane;\n";
    const old_at = std.mem.indexOf(u8, s, "void tf_exl3_rot_combine(").?;
    const new_at = std.mem.indexOf(u8, s, "void tf_exl3_rot_combpost(").?;
    const old = s[std.mem.indexOfPos(u8, s, old_at, head).?..std.mem.indexOfPos(u8, s, old_at, tail).?];
    const new = s[std.mem.indexOfPos(u8, s, new_at, head).?..std.mem.indexOfPos(u8, s, new_at, tail).?];
    try t.expect(old.len > 1500);
    try t.expectEqualStrings(old, new);
    const post_at = std.mem.indexOf(u8, s, "inline void tf_exl3_hc_post_col(").?;
    const pragma = std.mem.indexOfPos(u8, s, post_at, "#pragma clang fp contract(off)").?;
    try t.expect(pragma < std.mem.indexOfPos(u8, s, post_at, "const float mm").?);
    try t.expect(std.mem.indexOf(u8, s, "fp contract(on)") == null and std.mem.indexOf(u8, s, "fp contract(fast)") == null);
}
