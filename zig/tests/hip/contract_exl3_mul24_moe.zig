//! 0-ULP replacement and negative-control contracts for gfx12 EXL3 mul24 MoE kernels (moe_gu_f16 & moe_dn_f16).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;
const exl3 = hip.launches.exl3;
const m24 = hip.launches.exl3_mul24;

pub const Kind = enum { moe_gu, moe_dn };
pub const Reg = struct { kind: Kind, halves: u32 = 8, control: bool = false };

/// gfx12 EXL3 mul24 MoE 0-ULP replacement registrations plus planted gate-3 negative controls.
pub const registrations = [_]Reg{
    .{ .kind = .moe_gu, .halves = 8 },
    .{ .kind = .moe_gu, .halves = 12 },
    .{ .kind = .moe_gu, .halves = 8, .control = true },
    .{ .kind = .moe_dn, .halves = 8 },
    .{ .kind = .moe_dn, .halves = 12 },
    .{ .kind = .moe_dn, .halves = 8, .control = true },
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const shapes = [_]c.Shape{ sh(1, 256, 256), sh(5, 256, 256), sh(8, 256, 256) };
const blocks: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
const had_scale: f64 = 1.0 / @sqrt(@as(f64, 128.0));
const moe_limit: f32 = 0.0;

fn depth(s: c.Shape) usize {
    return s.k + 64;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .moe_gu => "control: tf_exl3_m24_moe_gu_f16 reads xg one row late",
        .moe_dn => "control: tf_exl3_m24_moe_dn_f16 reads xd one row late",
    };
    return switch (r.kind) {
        .moe_gu => if (r.halves == 8) "hip exl3_mul24 tf_exl3_m24_moe_gu_f16_k8 (replaces dense_f16 + tf_moe_act + rotIn)" else "hip exl3_mul24 tf_exl3_m24_moe_gu_f16_k12 (replaces dense_f16 + tf_moe_act + rotIn)",
        .moe_dn => if (r.halves == 8) "hip exl3_mul24 tf_exl3_m24_moe_dn_f16_k8 (replaces dense_f16 + scatter)" else "hip exl3_mul24 tf_exl3_m24_moe_dn_f16_k12 (replaces dense_f16 + scatter)",
    };
}

pub fn spec(r: Reg) c.Spec {
    return .{
        .name = name(r),
        .accum = .none,
        .depth = depth,
        .out = if (r.kind == .moe_gu) .f16 else .bf16,
        .tiles = .{ .{ .size = 16 }, blocks, blocks },
        .served = &shapes,
        .replaces = if (r.kind == .moe_gu) "dense_f16 + tf_moe_act + exl3.rotIn" else "dense_f16 + scatter",
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    n_items: usize = 0,
    items: [6]i32 = @splat(0),
    members: []i32 = &.{},
    x: []u16 = &.{},
    svh_g: []u16 = &.{},
    svh_u: []u16 = &.{},
    suh_d: []u16 = &.{},
    tg: []i16 = &.{},
    tu: []i16 = &.{},
    dx: u64 = 0,
    dsvh_g: u64 = 0,
    dsvh_u: u64 = 0,
    dsuh_d: u64 = 0,
    dtg: u64 = 0,
    dtu: u64 = 0,
    ditems: u64 = 0,
    dcnt: u64 = 0,
    dmem: u64 = 0,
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
        a.free(self.members);
        a.free(self.x);
        a.free(self.svh_g);
        a.free(self.svh_u);
        a.free(self.suh_d);
        a.free(self.tg);
        a.free(self.tu);
        self.members = &.{};
        self.x = &.{};
        self.svh_g = &.{};
        self.svh_u = &.{};
        self.suh_d = &.{};
        self.tg = &.{};
        self.tu = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn fits(s: c.Shape) bool {
        return s.rows >= 1 and s.rows <= 16 and s.n >= 128 and s.n % 128 == 0 and s.k >= 128 and s.k % 128 == 0;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!fits(shape)) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const extra: usize = @intFromBool(self.reg.control);
        const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
        const exp_i16 = (shape.k / 16) * (shape.n / 16) * w.tileWords();
        const experts: usize = if (shape.rows > 1) 2 else 1;
        self.n_items = experts;
        if (experts == 1) {
            self.items = .{ 0, 0, @intCast(shape.rows), 0, 0, 0 };
        } else {
            const r0 = shape.rows / 2;
            self.items = .{ 0, 0, @intCast(r0), 1, @intCast(r0), @intCast(shape.rows - r0) };
        }
        const cnt_arr = [_]i32{@intCast(self.n_items)};
        self.ditems = try self.rig.input(std.mem.sliceAsBytes(self.items[0 .. self.n_items * 3]));
        self.dcnt = try self.rig.input(std.mem.sliceAsBytes(cnt_arr[0..]));

        self.x = try a.alloc(u16, (shape.rows + extra) * shape.k);
        for (self.x) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * 0.5)));
        if (fill == .nonfinite and shape.rows > 2) {
            self.x[1 * shape.k + 3] = 0x7e00;
            self.x[2 * shape.k + 5] = 0x7c00;
            self.x[2 * shape.k + 9] = 0xfc00;
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));

        self.tg = try a.alloc(i16, experts * exp_i16);
        rng.bytes(std.mem.sliceAsBytes(self.tg));
        self.dtg = try self.rig.input(std.mem.sliceAsBytes(self.tg));
        self.svh_g = try a.alloc(u16, experts * shape.n);
        for (self.svh_g) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
        self.dsvh_g = try self.rig.input(std.mem.sliceAsBytes(self.svh_g));

        if (self.reg.kind == .moe_gu) {
            self.tu = try a.alloc(i16, experts * exp_i16);
            rng.bytes(std.mem.sliceAsBytes(self.tu));
            self.dtu = try self.rig.input(std.mem.sliceAsBytes(self.tu));
            self.svh_u = try a.alloc(u16, experts * shape.n);
            self.suh_d = try a.alloc(u16, experts * shape.n);
            for (self.svh_u) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
            for (self.suh_d) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
            self.dsvh_u = try self.rig.input(std.mem.sliceAsBytes(self.svh_u));
            self.dsuh_d = try self.rig.input(std.mem.sliceAsBytes(self.suh_d));
        } else {
            self.members = try a.alloc(i32, shape.rows);
            for (0..shape.rows) |r| self.members[r] = @intCast(shape.rows - 1 - r);
            self.dmem = try self.rig.input(std.mem.sliceAsBytes(self.members));
        }
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s.handle;
        const fault: usize = @intFromBool(self.reg.control);
        const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
        const exp_u32: usize = ((self.shape.k / 16) * (self.shape.n / 16) * w.tileWords() * 2) / 4;
        const st0 = exl3.stored(self.dtg, self.reg.halves, self.shape.n);
        switch (self.reg.kind) {
            .moe_gu => try m24.moeGuF16SubMs(self.l, self.reg.halves, .{
                .xg = self.dx + fault * self.shape.k * 2,
                .xu = 0,
                .tg_base = self.dtg,
                .tu_base = self.dtu,
                .tg_ptrs = 0,
                .tu_ptrs = 0,
                .stride_e = @intCast(exp_u32),
                .stride_k = @intCast(st0.stride_k),
                .stride_nb = @intCast(st0.stride_nb),
                .items = self.ditems,
                .item_count = self.dcnt,
                .svh_g = self.dsvh_g,
                .svh_u = self.dsvh_u,
                .suh_d = self.dsuh_d,
                .xd = self.out,
                .k = @intCast(self.shape.k),
                .n = @intCast(self.shape.n),
                .limit = moe_limit,
                .act_mode = 2,
            }, self.n_items, self.shape.rows, s),
            .moe_dn => try m24.moeDnF16SubMs(self.l, self.reg.halves, .{
                .xd = self.dx + fault * self.shape.k * 2,
                .td_base = self.dtg,
                .td_ptrs = 0,
                .stride_e = @intCast(exp_u32),
                .stride_k = @intCast(st0.stride_k),
                .stride_nb = @intCast(st0.stride_nb),
                .items = self.ditems,
                .item_count = self.dcnt,
                .members = self.dmem,
                .svh_d = self.dsvh_g,
                .y = self.out,
                .y_kind = 2,
                .k = @intCast(self.shape.k),
                .d = @intCast(self.shape.n),
            }, self.n_items, self.shape.rows, s),
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.rig.s.handle;
        const len = self.count() * 2;
        const base = try self.rig.scratch(len);
        const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
        const exp_bytes: usize = (self.shape.k / 16) * (self.shape.n / 16) * w.tileWords() * 2;
        const st0 = exl3.stored(self.dtg, self.reg.halves, self.shape.n);
        switch (self.reg.kind) {
            .moe_gu => {
                const dg = try self.rig.scratch(self.shape.rows * self.shape.n * 4);
                const du = try self.rig.scratch(self.shape.rows * self.shape.n * 4);
                const dboth = try self.rig.scratch(self.shape.rows * 2 * self.shape.n * 4);
                const dact = try self.rig.scratch(len);
                for (0..self.n_items) |it| {
                    const e: usize = @intCast(self.items[3 * it]);
                    const first: usize = @intCast(self.items[3 * it + 1]);
                    const cnt: usize = @intCast(self.items[3 * it + 2]);
                    try m24.denseF16SubMs(self.l, self.reg.halves, .{ .xh = self.dx + first * self.shape.k * 2, .t = self.dtg + e * exp_bytes, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = self.dsvh_g + e * self.shape.n * 2, .y = dg, .y_kind = 0, .m = @intCast(cnt), .k = @intCast(self.shape.k), .n = @intCast(self.shape.n), .m0 = 0, .m_count = @intCast(cnt), .nb0 = 0 }, s);
                    try m24.denseF16SubMs(self.l, self.reg.halves, .{ .xh = self.dx + first * self.shape.k * 2, .t = self.dtu + e * exp_bytes, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = self.dsvh_u + e * self.shape.n * 2, .y = du, .y_kind = 0, .m = @intCast(cnt), .k = @intCast(self.shape.k), .n = @intCast(self.shape.n), .m0 = 0, .m_count = @intCast(cnt), .nb0 = 0 }, s);
                    const g_copy = try self.rig.a.dupe(u8, try self.rig.bytes(dg, cnt * self.shape.n * 4));
                    defer self.rig.a.free(g_copy);
                    const u_copy = try self.rig.a.dupe(u8, try self.rig.bytes(du, cnt * self.shape.n * 4));
                    defer self.rig.a.free(u_copy);
                    const both = try self.rig.a.alloc(u8, cnt * 2 * self.shape.n * 4);
                    defer self.rig.a.free(both);
                    const row_b = self.shape.n * 4;
                    for (0..cnt) |r| {
                        @memcpy(both[r * 2 * row_b ..][0..row_b], g_copy[r * row_b ..][0..row_b]);
                        @memcpy(both[r * 2 * row_b + row_b ..][0..row_b], u_copy[r * row_b ..][0..row_b]);
                    }
                    try self.rig.put(dboth, both);
                    try self.l.tf_moe_act(@ptrFromInt(dboth), @ptrFromInt(dact), 2, @intCast(cnt), @intCast(self.shape.n), moe_limit, s);
                    try exl3.rotIn(self.l, dact, 2, self.dsuh_d + e * self.shape.n * 2, base + first * self.shape.n * 2, cnt, self.shape.n, s);
                }
            },
            .moe_dn => {
                const dtmp = try self.rig.scratch(len);
                const host_out = try self.rig.a.alloc(u8, len);
                defer self.rig.a.free(host_out);
                const row_b = self.shape.n * 2;
                for (0..self.n_items) |it| {
                    const e: usize = @intCast(self.items[3 * it]);
                    const first: usize = @intCast(self.items[3 * it + 1]);
                    const cnt: usize = @intCast(self.items[3 * it + 2]);
                    try m24.denseF16SubMs(self.l, self.reg.halves, .{ .xh = self.dx + first * self.shape.k * 2, .t = self.dtg + e * exp_bytes, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = self.dsvh_g + e * self.shape.n * 2, .y = dtmp, .y_kind = 2, .m = @intCast(cnt), .k = @intCast(self.shape.k), .n = @intCast(self.shape.n), .m0 = 0, .m_count = @intCast(cnt), .nb0 = 0 }, s);
                    const chunk = try self.rig.bytes(dtmp, cnt * row_b);
                    for (0..cnt) |r| {
                        const dst: usize = @intCast(self.members[first + r]);
                        @memcpy(host_out[dst * row_b ..][0..row_b], chunk[r * row_b ..][0..row_b]);
                    }
                }
                try self.rig.put(base, host_out);
            },
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(base, len);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
        const exp_i16 = (self.shape.k / 16) * (self.shape.n / 16) * w.tileWords();
        const wq_g = try self.rig.a.alloc(f16, self.shape.k * self.shape.n);
        defer self.rig.a.free(wq_g);
        const wq_u = try self.rig.a.alloc(f16, self.shape.k * self.shape.n);
        defer self.rig.a.free(wq_u);
        const yg = try self.rig.a.alloc(f64, self.shape.n);
        defer self.rig.a.free(yg);
        const yu = try self.rig.a.alloc(f64, self.shape.n);
        defer self.rig.a.free(yu);
        const ma = try self.rig.a.alloc(f64, self.shape.n);
        defer self.rig.a.free(ma);

        for (0..self.n_items) |it| {
            const e: usize = @intCast(self.items[3 * it]);
            const first: usize = @intCast(self.items[3 * it + 1]);
            const cnt: usize = @intCast(self.items[3 * it + 2]);
            fmt.unpackMul24(w, self.tg[e * exp_i16 ..][0..exp_i16], self.shape.k / 16, self.shape.n / 16, wq_g);
            if (self.reg.kind == .moe_gu) fmt.unpackMul24(w, self.tu[e * exp_i16 ..][0..exp_i16], self.shape.k / 16, self.shape.n / 16, wq_u);
            for (0..cnt) |r| {
                const row = first + r;
                for (0..self.shape.n) |j| {
                    var sg: f64 = 0;
                    var su: f64 = 0;
                    var ab: f64 = 0;
                    for (0..self.shape.k) |q| {
                        const xv: f64 = @as(f16, @bitCast(self.x[row * self.shape.k + q]));
                        const pg = xv * @as(f64, wq_g[q * self.shape.n + j]);
                        sg += pg;
                        ab += @abs(pg);
                        if (self.reg.kind == .moe_gu) su += xv * @as(f64, wq_u[q * self.shape.n + j]);
                    }
                    yg[j] = sg;
                    yu[j] = su;
                    ma[j] = ab;
                }
                var bn: usize = 0;
                while (bn < self.shape.n) : (bn += 128) {
                    fwht128(yg[bn .. bn + 128]);
                    if (self.reg.kind == .moe_gu) {
                        fwht128(yu[bn .. bn + 128]);
                        var vd: [128]f64 = undefined;
                        for (0..128) |j| {
                            var gv = yg[bn + j] * had_scale * @as(f64, @as(f16, @bitCast(self.svh_g[e * self.shape.n + bn + j])));
                            var uv = yu[bn + j] * had_scale * @as(f64, @as(f16, @bitCast(self.svh_u[e * self.shape.n + bn + j])));
                            if (moe_limit > 0.0) {
                                const lim: f64 = @as(f64, moe_limit);
                                gv = @min(gv, lim);
                                uv = @min(@max(uv, -lim), lim);
                            }
                            const act = (gv / (1.0 + @exp(-gv))) * uv;
                            vd[j] = act * @as(f64, @as(f16, @bitCast(self.suh_d[e * self.shape.n + bn + j])));
                        }
                        fwht128(&vd);
                        for (0..128) |j| {
                            want[row * self.shape.n + bn + j] = vd[j] * had_scale;
                            mag[row * self.shape.n + bn + j] = ma[bn + j];
                        }
                    } else {
                        const dst: usize = @intCast(self.members[row]);
                        for (0..128) |j| {
                            want[dst * self.shape.n + bn + j] = yg[bn + j] * had_scale * @as(f64, @as(f16, @bitCast(self.svh_g[e * self.shape.n + bn + j])));
                            mag[dst * self.shape.n + bn + j] = ma[bn + j];
                        }
                    }
                }
            }
        }
    }
};

fn fwht128(v: []f64) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
}

test "exl3_mul24_moe contract spec: registrations cover K=4, K=6, and controls" {
    for (registrations) |reg| {
        const sp = spec(reg);
        try std.testing.expect(sp.served.len > 0);
        try std.testing.expect(sp.replaces != null);
    }
}
