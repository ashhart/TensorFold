//! Contract gates 1-4 for EXL3 2D-grid linear, grouped MoE (rot_in + linear), and tiled plain_rows on HIP.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const dense = @import("contract_exl3.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;
const exl3 = hip.launches.exl3;

const experts = 3;
const x_div = 2;

pub const Kind = enum { grid, rot_grouped, linear_grouped, plain_rows };

/// What a registration launches; a control plants one fault and must go red at gate 3.
pub const Reg = struct { kind: Kind, halves: u32 = 8, bf16_out: bool = false, force_w4: bool = false, control: bool = false };

/// Grid linear (all widths + bf16 + w4), grouped rot_in, grouped linear (all widths), plain_rows, and one control each.
pub const registrations = blk: {
    var list: [exl3.widths.len * 2 + 8]Reg = undefined;
    var n: usize = 0;
    for (exl3.widths) |h| {
        list[n] = .{ .kind = .grid, .halves = h };
        n += 1;
    }
    list[n] = .{ .kind = .grid, .halves = 8, .bf16_out = true };
    n += 1;
    list[n] = .{ .kind = .grid, .halves = 8, .force_w4 = true };
    n += 1;
    list[n] = .{ .kind = .rot_grouped };
    n += 1;
    for (exl3.widths) |h| {
        list[n] = .{ .kind = .linear_grouped, .halves = h };
        n += 1;
    }
    list[n] = .{ .kind = .plain_rows };
    n += 1;
    list[n] = .{ .kind = .grid, .control = true };
    n += 1;
    list[n] = .{ .kind = .rot_grouped, .control = true };
    n += 1;
    list[n] = .{ .kind = .linear_grouped, .control = true };
    n += 1;
    list[n] = .{ .kind = .plain_rows, .control = true };
    n += 1;
    std.debug.assert(n == list.len);
    break :blk list;
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// grid: spans R=1, R=16, R=33 (>16 triggers gridDim.y > 1), both w4 (N=512) and w8 (N=8192, K=1024)
const grid_shapes = [_]c.Shape{
    sh(1, 512, 512), sh(16, 512, 512), sh(33, 512, 512), sh(19, 8192, 1024), sh(4, 8064, 1024),
};
// grouped: rows are routed pairs across 3 experts, testing R=1, R<=8, R=9..16, and >16 split into multiple items
const grouped_linear_shapes = [_]c.Shape{ sh(36, 512, 512), sh(16, 512, 2048), sh(5, 128, 512), sh(1, 256, 128) };
const grouped_rot_shapes = [_]c.Shape{ sh(36, 512, 128), sh(16, 2048, 128), sh(5, 128, 128) };
// plain_rows: multi-row tiled fp16 linear (partial and full 8-row tiles, partial columns and lanes)
const plain_rows_shapes = [_]c.Shape{ sh(19, 128, 2048), sh(8, 128, 512), sh(3, 17, 1000) };

fn plainDepth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 5;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .grid => "control: tf_exl3_linear_grid reads its input rows one row late",
        .rot_grouped => "control: tf_exl3_rot_in_grouped reads members one entry late",
        .linear_grouped => "control: tf_exl3_linear_grouped reads its xh rows one entry late",
        .plain_rows => "control: tf_exl3_plain_rows reads its input rows one row late",
    };
    switch (r.kind) {
        .rot_grouped => return "hip exl3 tf_exl3_rot_in_grouped (compacted items, bf16 rows to fp16 by expert)",
        .plain_rows => return "hip exl3 tf_exl3_plain_rows (8-row tiled fp16 weights over bf16 rows, fp32 out)",
        .grid => inline for (exl3.widths) |h| if (h == r.halves) {
            if (r.bf16_out) return std.fmt.comptimePrint("hip exl3 tf_exl3_linear_grid_k{d}_w4/_w8 ({d}-bit, bf16 out)", .{ h, h / 2 });
            if (r.force_w4) return std.fmt.comptimePrint("hip exl3 tf_exl3_linear_grid_k{d}_w4 ({d}-bit, shared w4)", .{ h, h / 2 });
            return std.fmt.comptimePrint("hip exl3 tf_exl3_linear_grid_k{d}_w4/_w8 ({d}-bit, 2D-grid fp32 out)", .{ h, h / 2 });
        },
        .linear_grouped => inline for (exl3.widths) |h| if (h == r.halves) {
            return std.fmt.comptimePrint("hip exl3 tf_exl3_linear_grouped_k{d} ({d}-bit compacted MoE, up to 16 rows/item)", .{ h, h / 2 });
        },
    }
    unreachable;
}

pub fn spec(r: Reg) c.Spec {
    if (r.kind == .plain_rows) return .{
        .name = name(r),
        .accum = .f32,
        .depth = plainDepth,
        .out = .f32,
        .tiles = .{ .{ .size = 8 }, .{ .size = 8 }, .{ .size = 32 } },
        .served = &plain_rows_shapes,
    };
    var s = dense.spec(.{ .rot = r.kind == .rot_grouped, .halves = r.halves, .bf16_out = r.bf16_out });
    s.name = name(r);
    s.served = switch (r.kind) {
        .grid => &grid_shapes,
        .rot_grouped => &grouped_rot_shapes,
        .linear_grouped => &grouped_linear_shapes,
        .plain_rows => unreachable,
    };
    if (r.kind == .rot_grouped or r.kind == .linear_grouped) s.tiles[0] = .{ .size = 16 };
    return s;
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    scale: []u16 = &.{},
    trellis: []i16 = &.{},
    items: []i32 = &.{},
    members: []i32 = &.{},
    item_count: usize = 0,
    max_rows: usize = 1,
    dx: u64 = 0,
    dscale: u64 = 0,
    dt: u64 = 0,
    ditems: u64 = 0,
    dmembers: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        const a = self.rig.a;
        a.free(self.x);
        a.free(self.scale);
        a.free(self.trellis);
        a.free(self.items);
        a.free(self.members);
        self.x = &.{};
        self.scale = &.{};
        self.trellis = &.{};
        self.items = &.{};
        self.members = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn random16(rng: std.Random, out: []u16) void {
        for (out) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    }

    fn width(self: *const Case, s: c.Shape) usize {
        return if (self.reg.kind == .rot_grouped) s.n else s.k;
    }

    /// Build compacted (items, members) for `pairs`: experts 0..2 tiled at 16, plus 1 skipped shared item.
    fn buildPlan(self: *Case, pairs: usize, extra_members: usize) !void {
        const a = self.rig.a;
        var counts = [_]usize{ 0, 0, 0 };
        var assigned = try a.alloc(i32, pairs);
        defer a.free(assigned);
        for (0..pairs) |p| {
            // Skew distribution so expert 0 exercises >16 tiling on larger shapes, while experts 1 & 2 test smaller R.
            const e: usize = if (p % 5 < 3) 0 else if (p % 5 == 3) 1 else 2;
            assigned[p] = @intCast(e);
            counts[e] += 1;
        }
        self.members = try a.alloc(i32, pairs + extra_members);
        @memset(self.members, 0);
        var item_list: std.ArrayList(i32) = .empty;
        defer item_list.deinit(a);
        var pos: usize = 0;
        var max_r: usize = 1;
        for (0..experts) |e| {
            const start = pos;
            for (0..pairs) |p| if (assigned[p] == @as(i32, @intCast(e))) {
                self.members[pos] = @intCast(p);
                pos += 1;
            };
            var off: usize = 0;
            while (off < counts[e]) : (off += 16) {
                const len = @min(16, counts[e] - off);
                max_r = @max(max_r, len);
                try item_list.appendSlice(a, &.{ @intCast(e), @intCast(start + off), @intCast(len) });
            }
        }
        // Append one skipped shared-expert item (e = experts) and one empty item (len = 0) to verify skip guards.
        try item_list.appendSlice(a, &.{ experts, 0, @intCast(@min(pairs, 4)) });
        try item_list.appendSlice(a, &.{ 0, 0, 0 });
        self.item_count = item_list.items.len / 3;
        self.max_rows = max_r;
        self.items = try item_list.toOwnedSlice(a);
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const k = self.width(shape);
        const ok = switch (self.reg.kind) {
            .grid, .linear_grouped => exl3.fits(shape.rows, k, shape.n),
            .rot_grouped => exl3.fits(shape.rows, k, 128),
            .plain_rows => exl3.plainFits(shape.rows, shape.n, k),
        };
        if (!ok) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const extra: usize = @intFromBool(self.reg.control);
        const is_grouped = self.reg.kind == .rot_grouped or self.reg.kind == .linear_grouped;
        if (is_grouped) try self.buildPlan(rows, extra);
        const x_rows = if (self.reg.kind == .rot_grouped) (rows - 1) / x_div + 1 else rows;
        self.x = try a.alloc(u16, (x_rows + extra) * k);
        switch (self.reg.kind) {
            .grid => {
                const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
                self.trellis = try a.alloc(i16, (k / 16) * (shape.n / 16) * w.tileWords());
                self.scale = try a.alloc(u16, shape.n);
                random16(rng, self.x);
                random16(rng, self.scale);
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                if (fill == .stress) {
                    @memset(self.trellis, @bitCast(@as(u16, 0xffff)));
                    @memset(self.scale, 0x3c00);
                    @memset(self.x, @bitCast(@as(f16, 4096)));
                }
                self.dt = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
            },
            .rot_grouped => {
                for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                self.scale = try a.alloc(u16, experts * k);
                random16(rng, self.scale);
                if (fill == .stress) for (self.x) |*v| {
                    v.* = c.toBf16(c.fromBf16(v.*) * 64);
                };
            },
            .linear_grouped => {
                const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
                self.trellis = try a.alloc(i16, experts * (k / 16) * (shape.n / 16) * w.tileWords());
                self.scale = try a.alloc(u16, experts * shape.n);
                random16(rng, self.x);
                random16(rng, self.scale);
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                if (fill == .stress) {
                    @memset(self.trellis, @bitCast(@as(u16, 0xffff)));
                    @memset(self.scale, 0x3c00);
                    @memset(self.x, @bitCast(@as(f16, 4096)));
                }
                self.dt = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
            },
            .plain_rows => {
                for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                self.scale = try a.alloc(u16, shape.n * k);
                random16(rng, self.scale);
                if (fill == .stress) {
                    @memset(self.x, c.toBf16(@as(f32, 4096)));
                    @memset(self.scale, @bitCast(@as(f16, -0.6513671875)));
                }
            },
        }
        if (fill == .nonfinite and rows > 2) {
            const half_in = self.reg.kind == .grid or self.reg.kind == .linear_grouped;
            const nan: u16 = if (half_in) 0x7e00 else 0x7fc0;
            const inf: u16 = if (half_in) 0x7c00 else 0x7f80;
            const r1: usize = if (self.reg.kind == .rot_grouped) 1 / x_div else 1;
            const r2: usize = if (self.reg.kind == .rot_grouped) 2 / x_div else 2;
            self.x[r1 * k + 3] = nan;
            self.x[r2 * k + 5] = inf;
            self.x[r2 * k + 9] = inf | 0x8000;
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dscale = try self.rig.input(std.mem.sliceAsBytes(self.scale));
        if (is_grouped) {
            self.ditems = try self.rig.input(std.mem.sliceAsBytes(self.items));
            self.dmembers = try self.rig.input(std.mem.sliceAsBytes(self.members));
        }
        const out_bytes: usize = if (self.reg.kind == .rot_grouped or self.reg.bf16_out) 2 else 4;
        self.out = try self.rig.output(self.count() * out_bytes);
        return true;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s.handle;
        const rows = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        const fault: u64 = @intFromBool(self.reg.control);
        switch (self.reg.kind) {
            .grid => {
                const t = exl3.stored(self.dt, self.reg.halves, n);
                const kind: c_int = if (self.reg.bf16_out) 2 else 0;
                try exl3.linearGrid(self.l, self.dx + fault * k * 2, t, self.dscale, self.out, kind, n, rows, k, n, self.reg.force_w4, s);
            },
            .rot_grouped => {
                const gp: exl3.GroupPlan = .{
                    .items = self.ditems,
                    .members = self.dmembers + fault * 4,
                    .count = self.item_count,
                    .experts = experts,
                    .pairs = rows,
                    .max_rows = self.max_rows,
                };
                try exl3.rotInGrouped(self.l, self.dx, 2, x_div, self.dscale, gp, self.out, n, s);
            },
            .linear_grouped => {
                const gp: exl3.GroupPlan = .{
                    .items = self.ditems,
                    .members = self.dmembers,
                    .count = self.item_count,
                    .experts = experts,
                    .pairs = rows,
                    .max_rows = self.max_rows,
                };
                try exl3.linearGrouped(self.l, self.dx + fault * k * 2, self.dt, self.reg.halves, self.dscale, gp, self.out, 0, n, k, n, s);
            },
            .plain_rows => try exl3.plainRows(self.l, self.dx + fault * k * 2, 2, self.dscale, self.out, 0, rows, n, k, s),
        }
        try self.rig.s.synchronize();
    }

    fn outputs(self: *Case, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.a;
        const rows = self.shape.rows;
        const n = self.shape.n;
        const k = self.width(self.shape);
        switch (self.reg.kind) {
            .grid => {
                var d = dense.Case.init(a, self.rig.r, self.rig.s, self.l, .{ .halves = self.reg.halves, .bf16_out = self.reg.bf16_out });
                d.shape = self.shape;
                d.x = self.x[0 .. rows * k];
                d.scale = self.scale;
                d.trellis = self.trellis;
                return d.outputs(want, mag, acc, order);
            },
            .plain_rows => {
                const t = try a.alloc(f64, k);
                defer a.free(t);
                for (0..rows) |r| for (0..n) |j| {
                    var abs: f64 = 0;
                    for (t, 0..) |*e, q| {
                        e.* = c.fromBf16(self.x[r * k + q]) * @as(f64, @as(f16, @bitCast(self.scale[j * k + q])));
                        abs += @abs(e.*);
                    }
                    var sum: f64 = 0;
                    for (t) |v| sum += v;
                    want[r * n + j] = if (acc) |ac| contract.rows.sumIn(ac, order, t) else sum;
                    if (mag) |m| m[r * n + j] = abs;
                };
                return;
            },
            .rot_grouped, .linear_grouped => {
                const rot = self.reg.kind == .rot_grouped;
                const per = if (rot) k else n;
                const words = if (rot) 0 else self.trellis.len / experts;
                const sub_x = try a.alloc(u16, 16 * k);
                defer a.free(sub_x);
                const sub_want = try a.alloc(f64, 16 * n);
                defer a.free(sub_want);
                const sub_mag = try a.alloc(f64, 16 * n);
                defer a.free(sub_mag);
                for (0..self.item_count) |it| {
                    const e_i = self.items[it * 3];
                    const start: usize = @intCast(self.items[it * 3 + 1]);
                    const len_i = self.items[it * 3 + 2];
                    if (len_i <= 0 or e_i < 0 or e_i >= experts) continue;
                    const e: usize = @intCast(e_i);
                    const len: usize = @intCast(len_i);
                    for (0..len) |r| {
                        const src = if (rot) @as(usize, @intCast(self.members[start + r])) / x_div else start + r;
                        @memcpy(sub_x[r * k ..][0..k], self.x[src * k ..][0..k]);
                    }
                    var d = dense.Case.init(a, self.rig.r, self.rig.s, self.l, .{ .rot = rot, .halves = self.reg.halves });
                    d.shape = if (rot) sh(len, k, 128) else sh(len, n, k);
                    d.x = sub_x[0 .. len * k];
                    d.scale = self.scale[e * per ..][0..per];
                    if (!rot) d.trellis = self.trellis[e * words ..][0..words];
                    try d.outputs(sub_want[0 .. len * n], if (mag != null) sub_mag[0 .. len * n] else null, acc, order);
                    for (0..len) |r| {
                        const dst = if (rot) start + r else @as(usize, @intCast(self.members[start + r]));
                        @memcpy(want[dst * n ..][0..n], sub_want[r * n ..][0..n]);
                        if (mag) |mm| @memcpy(mm[dst * n ..][0..n], sub_mag[r * n ..][0..n]);
                    }
                }
            },
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

comptime {
    var four = false;
    var eight = false;
    var multi_y = false;
    var most: usize = 0;
    for (grid_shapes) |s| {
        if (exl3.waves(s.k, s.n) == 8) eight = true else four = true;
        if (exl3.gridRowsY(s.rows, s.n) > 1) multi_y = true;
        most = @max(most, s.k);
    }
    for (grouped_linear_shapes ++ plain_rows_shapes) |s| most = @max(most, s.k);
    if (!four or !eight or !multi_y) @compileError("grid shapes must cover w4, w8 and multi-row gridDim.y > 1");
    if (most * 2668 >= 1 << 24) @compileError("stress sums are not exact in fp32");
}
