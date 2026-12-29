//! Muse Glimmer's HIP row norms under the gates: the NVFP4 embedding's norm, RMS with and without weight, the tail.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const Ops = @import("muse_glimmer_ops").Ops;
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;

pub const Which = enum { embed, rms, rms_bare, post_add };

/// Embedding rows the tests' table holds; ids index it like the vocabulary.
const table_rows = 48;
const bf16_why = "the bf16 output's rounding hides bf16 sums of squares; fp16 overflowing on the stress rows is shown";

/// Each thread's chain of n / 256 squares, the wave's five shuffles, the eight waves' partials and the square.
fn depth(s: c.Shape) usize {
    return s.n / 256 + 16;
}

const smoke = [_]c.Shape{ .{ .rows = 1, .n = m.hidden, .k = m.hidden }, .{ .rows = 7, .n = m.hidden, .k = m.hidden } };
const full = smoke ++ [_]c.Shape{ .{ .rows = 32, .n = m.hidden, .k = m.hidden }, .{ .rows = 2048, .n = m.hidden, .k = m.hidden } };

fn spec(which: Which, profile: Profile) c.Spec {
    return .{
        .name = switch (which) {
            .embed => "hip Muse Glimmer embed norm",
            .rms => "hip Muse Glimmer rms",
            .rms_bare => "hip Muse Glimmer rms weightless",
            .post_add => "hip Muse Glimmer post-add rms",
        },
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .out = .bf16,
        .in_place = which == .post_add,
        .served = m.pick(profile, &smoke, &full),
        .tiles = .{ .{}, .{ .size = 256, .step = 16, .min = 16 }, .{} },
        .sums = .{ .bf16 = 0, .why = bf16_why },
    };
}

pub const Norm = struct {
    const vt = g.hooks(Norm);
    rig: Rig,
    ops: *const Ops,
    which: Which,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    global: f32 = 1,
    /// The rows normed first: the embedding's rounded values, rms's x, or the tail's o.
    x: []f64 = &.{},
    h: []f64 = &.{},
    w: []f64 = &.{},
    nw: []f64 = &.{},
    r: []f64 = &.{},
    hn: []f64 = &.{},
    inv2: []f64 = &.{},
    dev: struct { x: u64 = 0, ids: u64 = 0, codes: u64 = 0, scales: u64 = 0, h0: u64 = 0, w: u64 = 0, nw: u64 = 0, h: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const Ops, which: Which, profile: Profile) Norm {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .which = which, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Norm) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *Norm) g.Kernel {
        return .{ .spec = spec(p.which, p.profile), .ctx = p, .vt = &vt };
    }

    pub fn count(p: *Norm) usize {
        return p.shape.rows * p.shape.n * @as(usize, if (p.which == .post_add) 2 else 1);
    }

    pub fn prepare(p: *Norm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const n = shape.n;
        if (shape.rows == 0 or shape.rows > 2048 or n == 0 or n % 16 != 0 or n > m.hidden) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        p.fill = fill;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        p.x = try a.alloc(f64, shape.rows * n);
        p.w = try a.alloc(f64, n);
        @memset(p.w, 1);
        if (p.which == .embed) try p.embed(a, rng) else try p.rowsIn(a, rng);
        return true;
    }

    fn embed(p: *Norm, a: std.mem.Allocator, rng: std.Random) !void {
        const n = p.shape.n;
        const codes = try a.alloc(u8, table_rows * n / 2);
        const scales = try a.alloc(u8, table_rows * n / 16);
        const ids = try a.alloc(i32, p.shape.rows);
        rng.bytes(codes);
        // stress: scale 4 and global 1, so every value is an integer and every sum of squares exact in fp32
        for (scales) |*s| s.* = if (p.fill == .stress) 0x48 else rng.uintLessThan(u8, 0x7f);
        p.global = if (p.fill == .stress) 1 else 0.0123;
        for (ids, 0..) |*id, i| id.* = switch (i) {
            0 => table_rows - 1,
            1 => 0,
            else => @intCast(rng.uintLessThan(u32, table_rows)),
        };
        if (p.fill == .nonfinite) scales[(table_rows - 1) * (n / 16) + n / 32] = 0x7f;
        for (ids, 0..) |id, r| {
            const row = codes[@as(usize, @intCast(id)) * n / 2 ..][0 .. n / 2];
            for (0..n) |j| {
                const level = m.e2m1(m.nibble(row, j)) * m.e4m3(scales[@as(usize, @intCast(id)) * (n / 16) + j / 16]);
                // level x scale is exact in f32; the global's product rounds there, then once to bf16
                p.x[r * n + j] = m.bf(@as(f32, @floatCast(level)) * p.global);
            }
        }
        p.dev.ids = try p.rig.input(std.mem.sliceAsBytes(ids));
        p.dev.codes = try p.rig.input(codes);
        p.dev.scales = try p.rig.input(scales);
        p.dev.out = try p.rig.output(p.shape.rows * n * 2);
    }

    fn rowsIn(p: *Norm, a: std.mem.Allocator, rng: std.Random) !void {
        const n = p.shape.n;
        const xb = try a.alloc(u16, p.shape.rows * n);
        stressOr(rng, xb, n, p.fill, 1);
        if (p.fill == .nonfinite) m.plant(xb, n);
        for (p.x, xb) |*v, b| v.* = m.val(b);
        p.dev.x = try p.rig.input(std.mem.sliceAsBytes(xb));
        if (p.which != .rms_bare) {
            const w32 = try a.alloc(f32, n);
            m.randomF32(rng, w32, 0.5, 1.5);
            // stress: pw 0 makes r exactly 0, so h passes through and the second sum carries gate 4
            if (p.which == .post_add and p.fill == .stress) @memset(w32, 0);
            for (p.w, w32) |*v, b| v.* = b;
            p.dev.w = try p.rig.input(std.mem.sliceAsBytes(w32));
        }
        if (p.which == .post_add) {
            const hb = try a.alloc(u16, p.shape.rows * n);
            stressOr(rng, hb, n, p.fill, 4);
            p.h = try a.alloc(f64, hb.len);
            for (p.h, hb) |*v, b| v.* = m.val(b);
            p.dev.h0 = try p.rig.input(std.mem.sliceAsBytes(hb));
            const nw32 = try a.alloc(f32, n);
            m.randomF32(rng, nw32, 0.5, 1.5);
            p.nw = try a.alloc(f64, n);
            for (p.nw, nw32) |*v, b| v.* = b;
            p.dev.nw = try p.rig.input(std.mem.sliceAsBytes(nw32));
            p.dev.h = try p.rig.output(hb.len * 2);
        }
        p.dev.out = try p.rig.output(p.shape.rows * n * 2);
    }

    /// Random rows (every 64th value 20x), or gate 4's integers whose squares sum exactly in fp32.
    fn stressOr(rng: std.Random, out: []u16, n: usize, fill: g.Fill, scale: f32) void {
        for (out, 0..) |*v, i| {
            const j = i % n;
            v.* = m.bits(if (fill == .stress)
                @as(f64, @floatFromInt(rng.uintLessThan(u32, 65))) - 32
            else
                (rng.float(f64) * 2 - 1) * scale * @as(f64, if (j % 64 == 7) 20 else 1));
        }
    }

    pub fn run(p: *Norm) !void {
        const s = p.rig.s;
        const n = p.shape.n;
        const R = p.shape.rows;
        switch (p.which) {
            .embed => {
                const table: @import("muse_glimmer_ops").Table = .{ .codes = p.dev.codes, .scales = p.dev.scales, .global = p.global, .k = n };
                try p.ops.embedNorm(s, p.dev.ids, table, p.dev.out, R, m.rms_eps);
            },
            .rms, .rms_bare => try p.ops.rms(s, p.dev.x, p.dev.w, p.dev.out, R, n, m.rms_eps),
            .post_add => {
                const h: hip.DeviceBuffer = .{ .r = p.rig.r, .ptr = @ptrFromInt(p.dev.h), .len = R * n * 2 };
                try h.copyFromAsync(0, p.dev.h0, R * n * 2, s);
                try p.ops.postAddRms(s, p.dev.x, p.dev.h, p.dev.w, m.post_eps, p.dev.nw, m.rms_eps, p.dev.out, R, n);
            },
        }
        try s.synchronize();
    }

    pub fn reference(p: *Norm, want: []f64, mag: []f64) !void {
        try p.model(null, .sequential, want);
        for (mag, want) |*v, w| v.* = @abs(w);
    }

    pub fn simulate(p: *Norm, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.model(acc, order, out);
    }

    /// 1 / rms of a row, its sum of squares in float64 or replayed in `acc`.
    fn inverse(acc: ?c.Accum, order: g.Order, xs: []const f64, sq: []f64, eps: f32) f64 {
        var sum: f64 = 0;
        for (sq, xs) |*s, x| {
            s.* = x * x;
            sum += s.*;
        }
        if (acc) |a| sum = rows.sumIn(a, order, sq);
        return 1 / @sqrt(sum / @as(f64, @floatFromInt(xs.len)) + eps);
    }

    fn model(p: *Norm, acc: ?c.Accum, order: g.Order, out: []f64) !void {
        const n = p.shape.n;
        const N = p.shape.rows * n;
        const sq = try p.rig.a.alloc(f64, n);
        defer p.rig.a.free(sq);
        const keep = p.which == .post_add and acc == null;
        if (keep) {
            const a = p.arena.allocator();
            p.r = try a.alloc(f64, N);
            p.hn = try a.alloc(f64, N);
            p.inv2 = try a.alloc(f64, p.shape.rows);
        }
        const hn = try p.rig.a.alloc(f64, n);
        defer p.rig.a.free(hn);
        for (0..p.shape.rows) |row| {
            const xs = p.x[row * n ..][0..n];
            const o = out[row * n ..][0..n];
            if (p.which != .post_add) {
                const inv = inverse(acc, order, xs, sq, m.rms_eps);
                for (o, xs, p.w) |*v, x, w| v.* = x * inv * w;
                continue;
            }
            const inv = inverse(acc, order, xs, sq, m.post_eps);
            for (hn, xs, p.h[row * n ..][0..n], p.w, 0..) |*v, x, h, w, j| {
                const r = m.bf(x * inv * w);
                v.* = m.bf(h + r);
                if (keep) p.r[row * n + j] = r;
            }
            @memcpy(o, hn);
            if (keep) @memcpy(p.hn[row * n ..][0..n], hn);
            const inv2 = inverse(acc, order, hn, sq, m.rms_eps);
            if (keep) p.inv2[row] = inv2;
            for (out[N + row * n ..][0..n], hn, p.nw) |*v, h, w| v.* = h * inv2 * w;
        }
    }

    /// The tail's two rounding points: r's rounding can flip with its fp32 error, and that flip carries into h and x.
    pub fn bounds(p: *Norm, want: []const f64, mag: []const f64, allow: []f64) !void {
        const s = spec(p.which, p.profile);
        if (p.which != .post_add) {
            for (allow, want, mag) |*l, w, v| l.* = c.bound(s, p.shape, w, v);
            return;
        }
        const n = p.shape.n;
        const N = p.shape.rows * n;
        const e1 = m.gamma(depth(p.shape)) / 2 + s.ops * m.u32_;
        const dhs = try p.rig.a.alloc(f64, n);
        defer p.rig.a.free(dhs);
        for (0..p.shape.rows) |row| {
            var dsum: f64 = 0;
            var sum: f64 = 0;
            for (dhs, 0..) |*dh, j| {
                const i = row * n + j;
                const dr = @abs(p.r[i]) * (e1 + 0x1p-7);
                dh.* = if (dr == 0) 0 else dr + 0x1p-7 * @abs(p.hn[i]);
                allow[i] = m.store(want[i], dh.*);
                dsum += 2 * @abs(p.hn[i]) * dh.*;
                sum += p.hn[i] * p.hn[i];
            }
            const rel = 0.5 * dsum / (sum + @as(f64, @floatFromInt(n)) * m.rms_eps) + e1;
            for (dhs, 0..) |dh, j| {
                const i = N + row * n + j;
                allow[i] = m.store(want[i], dh * p.inv2[row] * @abs(p.nw[j]) + @abs(want[i]) * rel);
            }
        }
    }
};
