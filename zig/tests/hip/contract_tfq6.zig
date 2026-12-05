//! TFQ v6 wave32 A8 Hadamard MoE contract (quant/tfq6_moe.hip) against core.tfq6_format and planted controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;

const tfq6 = core.tfq6_format;
const c = core.contract.spec;
const g = core.contract.gates;

/// The `tfq6` contract entry (contract_families.zig): gate+up and down in bf16/f32, plus S_u/S_v controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var mod = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.tfq6)]);
    defer mod.unload();
    const fns = try hip.tfq6.Fns.load(mod);
    var ctl_mod = try hip.Module.load(&r, &controls.bytes);
    defer ctl_mod.unload();
    const ctl_gu = try ctl_mod.function("tf_ctl_tfq6_moe_gu_omit_su");
    const ctl_down = try ctl_mod.function("tf_ctl_tfq6_moe_down_omit_sv");

    var cases = [_]Case{
        Case.init(a, &r, s, fns, null, .gu, false, false, false, profile),
        Case.init(a, &r, s, fns, null, .gu, true, false, false, profile),
        Case.init(a, &r, s, fns, null, .gu, false, false, true, profile),
        Case.init(a, &r, s, fns, null, .down, false, false, false, profile),
        Case.init(a, &r, s, fns, null, .down, true, false, false, profile),
        Case.init(a, &r, s, fns, null, .down, false, false, true, profile),
        Case.init(a, &r, s, fns, ctl_gu, .gu, true, true, false, profile),
        Case.init(a, &r, s, fns, ctl_down, .down, true, true, false, profile),
    };
    defer for (&cases) |*x| x.deinit();
    var list: [cases.len]g.Kernel = undefined;
    for (&cases, &list) |*x, *k| k.* = x.kernel();
    var t: g.Tally = .{};
    try g.runAll(a, &list, 0x7466, &t);
    return t;
}

const Op = enum { gu, down };

const smoke_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 256, .k = 256 },
    .{ .rows = 11, .n = 128, .k = 512 },
};

const full_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 1, .n = 256, .k = 512 },
    .{ .rows = 4, .n = 256, .k = 512 },
    .{ .rows = 8, .n = 128, .k = 256 },
    .{ .rows = 11, .n = 256, .k = 512 },
    .{ .rows = 1, .n = 512, .k = 2048 },
};

const batched_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 128, .k = 256 },
    .{ .rows = 11, .n = 256, .k = 512 },
};

const control_shapes = [_]c.Shape{.{ .rows = 2, .n = 128, .k = 256 }};

fn depthOf(s: c.Shape) usize {
    return (s.k / 128) + 8;
}

fn specOf(op: Op, f32_io: bool, is_ctl: bool, is_batched: bool, profile: Profile) c.Spec {
    const name = switch (op) {
        .gu => if (is_ctl) "control: tfq6 moe_gu_a8 omits S_u calibration" else if (is_batched) "hip tfq6 moe_gu_a8 batched == solo (bf16)" else if (f32_io) "hip tfq6 moe_gu_a8 (f32)" else "hip tfq6 moe_gu_a8 (bf16)",
        .down => if (is_ctl) "control: tfq6 moe_down_a8 omits S_v calibration" else if (is_batched) "hip tfq6 moe_down_a8 batched == solo (bf16)" else if (f32_io) "hip tfq6 moe_down_a8 (f32)" else "hip tfq6 moe_down_a8 (bf16)",
    };
    const served: []const c.Shape = if (is_ctl) &control_shapes else if (is_batched) &batched_shapes else if (profile == .smoke) &smoke_shapes else &full_shapes;
    return .{
        .name = name,
        .accum = if (op == .gu or is_ctl or is_batched) .none else .f32,
        .depth = depthOf,
        .ops = if (op == .gu) 24 else 16,
        .out = if (f32_io) .f32 else .bf16,
        .replaces = if (is_batched) (if (op == .gu) "tf_tfq6_moe_gu_a8 solo (nrows=1)" else "tf_tfq6_moe_down_a8 solo (nrows=1)") else null,
        .served = served,
        .sums = .{ .f16 = 100, .bf16 = 100, .exact = false },
    };
}

fn fwht128F32(v: *[128]f32) void {
    for ([_]usize{ 4, 8, 16, 32, 64, 1, 2 }) |bit| {
        for (0..128) |i| {
            if ((i & bit) != 0) continue;
            const a = v[i];
            const b = v[i + bit];
            v[i] = a + b;
            v[i + bit] = a - b;
        }
    }
    for (v) |*x| x.* *= 0.08838834764831845;
}

fn quantA8F32(rot: [128]f32, out_q: *[128]i8) f32 {
    for (rot) |v| if (!std.math.isFinite(v)) {
        @memset(out_q, 0);
        return std.math.nan(f32);
    };
    var amax: f32 = 0;
    for (rot) |v| amax = @max(amax, @abs(v));
    if (amax == 0) {
        @memset(out_q, 0);
        return 0;
    }
    const sc = amax / 127.0;
    const inv = 1.0 / sc;
    for (rot, out_q) |v, *q| q.* = @intFromFloat(std.math.clamp(tfq6.rintF64(@floatCast(v * inv)), -127.0, 127.0));
    return sc;
}

fn matvecA8Host(
    words: []const u32,
    scales: []const u16,
    su: ?[]const u16,
    sv: ?[]const u16,
    x: []const f32,
    r: usize,
    cols: usize,
    rate_x2: u32,
    accum: c.Accum,
    order: g.Order,
    y_out: []f64,
    mag_out: ?[]f64,
) !void {
    const rp = try tfq6.rateSpec(rate_x2);
    const nbr = r / 128;
    const nbc = cols / 128;
    const unit: f64 = @floatCast(rp.unitF32());
    var tile: [256]i8 = undefined;
    var qblk = try std.heap.page_allocator.alloc([128]i8, nbc);
    defer std.heap.page_allocator.free(qblk);
    var scblk = try std.heap.page_allocator.alloc(f32, nbc);
    defer std.heap.page_allocator.free(scblk);
    for (0..nbc) |bc| {
        var rot: [128]f32 = undefined;
        for (0..128) |lc| {
            const suf: f32 = if (su) |s| @floatCast(@as(f16, @bitCast(s[bc * 128 + lc]))) else 1.0;
            rot[lc] = x[bc * 128 + lc] * suf;
        }
        fwht128F32(&rot);
        scblk[bc] = quantA8F32(rot, &qblk[bc]);
    }
    for (0..nbr) |br| {
        var acc: [128]f64 = @splat(0);
        var mag: [128]f64 = @splat(0);
        var terms = try std.heap.page_allocator.alloc([128]f64, nbc);
        defer std.heap.page_allocator.free(terms);
        for (0..nbc) |bc| {
            const idx = br * nbc + bc;
            const fsc: f64 = @as(f64, @floatCast(@as(f16, @bitCast(scales[idx])))) * unit;
            const sc: f64 = fsc * @as(f64, scblk[bc]);
            const b_off = idx * rp.block128Words();
            var dot: [128]i32 = @splat(0);
            for (0..8) |tc8| for (0..8) |tr8| {
                try tfq6.decodeTileI8(words[b_off + (8 * tc8 + tr8) * rp.w_tot ..][0..rp.w_tot], rate_x2, &tile, null);
                for (0..16) |lr| {
                    var s: i32 = 0;
                    for (0..16) |lc| s += @as(i32, tile[lr * 16 + lc]) * @as(i32, qblk[bc][tc8 * 16 + lc]);
                    dot[tr8 * 16 + lr] += s;
                }
            };
            for (0..128) |lr| {
                terms[bc][lr] = @as(f64, @floatFromInt(dot[lr])) * sc;
                mag[lr] += @abs(terms[bc][lr]);
            }
        }
        for (0..128) |lr| acc[lr] = reduceOrder(terms, nbc, lr, accum, order);
        tfq6.fwht128(&acc);
        var msum: f64 = 0;
        for (mag) |m| msum += m;
        const mrow = msum / @sqrt(128.0);
        for (0..128) |lr| {
            const row = br * 128 + lr;
            const svf: f64 = if (sv) |s| @floatCast(@as(f16, @bitCast(s[row]))) else 1.0;
            y_out[row] = acc[lr] * svf;
            if (mag_out) |mo| mo[row] = @max(@abs(y_out[row]), mrow * @abs(svf));
        }
    }
}

fn roundAcc(v: f64, accum: c.Accum) f64 {
    return switch (accum) {
        .f32 => @as(f32, @floatCast(v)),
        .f16 => @as(f16, @floatCast(v)),
        .bf16 => c.fromBf16(c.toBf16(@floatCast(v))),
        .none => v,
    };
}

fn reduceOrder(terms: []const [128]f64, nbc: usize, lr: usize, accum: c.Accum, order: g.Order) f64 {
    if (accum == .none) {
        var s: f64 = 0;
        for (0..nbc) |bc| s += terms[bc][lr];
        return s;
    }
    return switch (order) {
        .sequential => blk: {
            var s: f64 = 0;
            for (0..nbc) |bc| s = roundAcc(s + roundAcc(terms[bc][lr], accum), accum);
            break :blk s;
        },
        .strided => blk: {
            var s: f64 = 0;
            var p: usize = 0;
            while (p < 2) : (p += 1) {
                var bc = p;
                while (bc < nbc) : (bc += 2) s = roundAcc(s + roundAcc(terms[bc][lr], accum), accum);
            }
            break :blk s;
        },
        .pairwise => pairSum(terms, 0, nbc, lr, accum),
    };
}

fn pairSum(terms: []const [128]f64, lo: usize, hi: usize, lr: usize, accum: c.Accum) f64 {
    if (hi - lo == 1) return roundAcc(terms[lo][lr], accum);
    const mid = lo + (hi - lo) / 2;
    return roundAcc(pairSum(terms, lo, mid, lr, accum) + pairSum(terms, mid, hi, lr, accum), accum);
}

const Case = struct {
    rig: Rig,
    fns: hip.tfq6.Fns,
    planted: ?hip.Function,
    op: Op,
    f32_io: bool,
    is_ctl: bool,
    is_batched: bool,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    rate_g: u32 = 9,
    rate_u: u32 = 9,
    rate_d: u32 = 9,
    same_su: bool = true,
    has_sentinel: bool = false,
    x_f32: []f32 = &.{},
    words: []u32 = &.{},
    scales: []u16 = &.{},
    su_sv: []u16 = &.{},
    metas: []tfq6.ExpertMeta = &.{},
    items: []i32 = &.{},
    members: []i32 = &.{},
    layer: hip.tfq6.Layer = undefined,
    dx: u64 = 0,
    ditems: u64 = 0,
    dmembers: u64 = 0,
    dout: u64 = 0,
    out_pairs: usize = 0,

    fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, fns: hip.tfq6.Fns, planted: ?hip.Function, op: Op, f32_io: bool, is_ctl: bool, is_batched: bool, profile: Profile) Case {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .fns = fns, .planted = planted, .op = op, .f32_io = f32_io, .is_ctl = is_ctl, .is_batched = is_batched, .profile = profile, .arena = .init(a) };
    }

    fn deinit(self: *Case) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    const vt_ref: g.VTable = blk: {
        var v = g.hooks(Case);
        v.release = releaseHook;
        break :blk v;
    };

    const vt_rep: g.VTable = blk: {
        var v = g.hooks(Case);
        v.release = releaseHook;
        v.replaced = replacedHook;
        break :blk v;
    };

    fn releaseHook(ctx: *anyopaque) void {
        const self: *Case = @ptrCast(@alignCast(ctx));
        self.rig.reset();
        _ = self.arena.reset(.free_all);
    }

    fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = specOf(self.op, self.f32_io, self.is_ctl, self.is_batched, self.profile),
            .ctx = self,
            .vt = if (self.is_batched) &vt_rep else &vt_ref,
            .control = if (self.is_ctl) .shapes else null,
        };
    }

    pub fn count(self: *const Case) usize {
        return self.out_pairs * self.shape.n;
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or (s.n & 127) != 0 or (s.k & 127) != 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = s;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        // Pick rates covering 3..12 across shapes/seeds; stress fixes rate 8 for clean integer cancellation.
        const smoke_rates = [_]u32{ 7, 9, 12 };
        const idx_r: usize = @intCast(seed % 10);
        self.rate_g = if (fill == .stress) 8 else if (self.profile == .smoke) smoke_rates[idx_r % 3] else @intCast(3 + idx_r);
        self.rate_u = if (fill == .stress) 8 else if (self.profile == .smoke) smoke_rates[(idx_r + 1) % 3] else @intCast(3 + ((idx_r + 3) % 10));
        self.rate_d = if (fill == .stress) 8 else if (self.profile == .smoke) smoke_rates[(idx_r + 2) % 3] else @intCast(3 + ((idx_r + 5) % 10));
        self.same_su = (seed & 1) == 0;
        self.has_sentinel = self.op == .down and fill == .random and !self.is_ctl and !self.is_batched;

        const dims: usize = if (self.op == .gu) s.k else s.n;
        const inter: usize = if (self.op == .gu) s.n else s.k;
        const n_experts: usize = 2;
        self.out_pairs = s.rows + @as(usize, @intFromBool(self.has_sentinel));

        const nbc_k = s.k / 128;
        self.x_f32 = try a.alloc(f32, self.out_pairs * s.k);
        for (self.x_f32, 0..) |*v, i| {
            if (fill == .stress) {
                const bc = (i % s.k) / 128;
                const mid_n: f32 = @floatFromInt(@max(nbc_k -| 2, 1));
                const raw: f32 = if (bc == 0) 64.0 else if (bc + 1 == nbc_k) -64.0 else 12.0 / mid_n;
                v.* = if (self.f32_io) raw else c.fromBf16(c.toBf16(raw));
            } else {
                const raw = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                v.* = if (self.f32_io) raw else c.fromBf16(c.toBf16(raw));
            }
        }
        if (fill == .nonfinite and self.x_f32.len > 0) {
            self.x_f32[0] = std.math.nan(f32);
            if (s.rows > 1) self.x_f32[s.k] = std.math.inf(f32);
            if (s.rows > 2) self.x_f32[2 * s.k] = -std.math.inf(f32);
        }

        if (self.f32_io) {
            self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x_f32));
        } else {
            const x16 = try a.alloc(u16, self.x_f32.len);
            for (x16, self.x_f32) |*dst, src| dst.* = c.toBf16(src);
            self.dx = try self.rig.input(std.mem.sliceAsBytes(x16));
        }

        const wg_n: usize = @intCast(try tfq6.tensorU32Words(@intCast(inter), @intCast(dims), self.rate_g));
        const wu_n: usize = @intCast(try tfq6.tensorU32Words(@intCast(inter), @intCast(dims), self.rate_u));
        const wd_n: usize = @intCast(try tfq6.tensorU32Words(@intCast(dims), @intCast(inter), self.rate_d));
        const sc_gu: usize = tfq6.matScales(@intCast(inter), @intCast(dims));
        const sc_d: usize = tfq6.matScales(@intCast(dims), @intCast(inter));

        self.words = try a.alloc(u32, n_experts * (wg_n + wu_n + wd_n));
        for (self.words) |*w| w.* = rng.int(u32);
        self.scales = try a.alloc(u16, n_experts * (sc_gu * 2 + sc_d));
        for (self.scales) |*sc| {
            const f: f16 = @as(f16, 0.0625) + @as(f16, @floatFromInt(rng.uintLessThan(u8, 4))) * 0.03125;
            sc.* = @bitCast(f);
        }
        if (fill == .stress and self.op == .down) {
            const rp = try tfq6.rateSpec(self.rate_d);
            const bw: usize = rp.block128Words();
            const nbr_d = dims / 128;
            const d_w0 = wg_n + wu_n;
            const d_s0 = sc_gu * 2;
            for (0..nbr_d) |br| {
                const blk0 = self.words[d_w0 + br * nbc_k * bw ..][0..bw];
                for (0..nbc_k) |bc| {
                    if (bc > 0) @memcpy(self.words[d_w0 + (br * nbc_k + bc) * bw ..][0..bw], blk0);
                    const f: f16 = if (bc == 0 or bc + 1 == nbc_k) @as(f16, 64.0) else @as(f16, 2.0);
                    self.scales[d_s0 + br * nbc_k + bc] = @bitCast(f);
                }
            }
        }

        const cal_vals = [_]f16{ 0.5, 2.0, 0.25, 1.5, 0.75, 4.0, 0.125, 1.0 };
        const su_sv_len = n_experts * (dims * 2 + inter * 3 + dims);
        self.su_sv = try a.alloc(u16, su_sv_len);
        for (self.su_sv, 0..) |*v, i| v.* = @bitCast(if (fill == .stress) @as(f16, 1.0) else cal_vals[(i * 3 + 1) % cal_vals.len]);

        self.metas = try a.alloc(tfq6.ExpertMeta, n_experts);
        var w_off: u64 = 0;
        var s_off: u32 = 0;
        var c_off: u32 = 0;
        for (self.metas) |*em| {
            const g_su = c_off;
            c_off += @intCast(dims);
            const u_su = if (self.same_su) g_su else blk: {
                const o = c_off;
                c_off += @intCast(dims);
                break :blk o;
            };
            const g_sv = c_off;
            c_off += @intCast(inter);
            const u_sv = c_off;
            c_off += @intCast(inter);
            const d_su = c_off;
            c_off += @intCast(inter);
            const d_sv = c_off;
            c_off += @intCast(dims);
            em.* = .{
                .gate_word_off = w_off,
                .up_word_off = w_off + wg_n,
                .down_word_off = w_off + wg_n + wu_n,
                .gate_sc_off = s_off,
                .up_sc_off = s_off + @as(u32, @intCast(sc_gu)),
                .down_sc_off = s_off + @as(u32, @intCast(sc_gu * 2)),
                .gate_su_off = g_su,
                .gate_sv_off = g_sv,
                .up_su_off = u_su,
                .up_sv_off = u_sv,
                .down_su_off = d_su,
                .down_sv_off = d_sv,
                .gate_rate_x2 = self.rate_g,
                .up_rate_x2 = self.rate_u,
                .down_rate_x2 = self.rate_d,
                .flags = 1 | 2 | 4 | 8 | 16 | 32 | 64,
            };
            w_off += wg_n + wu_n + wd_n;
            s_off += @intCast(sc_gu * 2 + sc_d);
        }

        const n_items: usize = if (self.has_sentinel) 2 else 1;
        self.items = try a.alloc(i32, n_items * 3);
        self.members = try a.alloc(i32, self.out_pairs);
        self.items[0] = 0;
        self.items[1] = 0;
        self.items[2] = @intCast(s.rows);
        for (0..s.rows) |i| self.members[i] = @intCast(i);
        if (self.has_sentinel) {
            self.items[3] = -1;
            self.items[4] = @intCast(s.rows);
            self.items[5] = 1;
            self.members[s.rows] = @intCast(s.rows);
        }

        self.layer = .{
            .words = try self.rig.input(std.mem.sliceAsBytes(self.words)),
            .scales = try self.rig.input(std.mem.sliceAsBytes(self.scales)),
            .su_sv = try self.rig.input(std.mem.sliceAsBytes(self.su_sv)),
            .metas = try self.rig.input(std.mem.sliceAsBytes(self.metas)),
            .dims = @intCast(dims),
            .inter = @intCast(inter),
            .experts = @intCast(n_experts),
        };
        self.ditems = try self.rig.input(std.mem.sliceAsBytes(self.items));
        self.dmembers = try self.rig.input(std.mem.sliceAsBytes(self.members));
        const elem_sz: usize = if (self.f32_io) 4 else 2;
        self.dout = try self.rig.output(self.out_pairs * s.n * elem_sz);
        return true;
    }

    pub fn run(self: *Case) !void {
        const fl: hip.tfq6.Flags = .{ .in_f32 = self.f32_io, .out_f32 = self.f32_io };
        const n_items = self.items.len / 3;
        switch (self.op) {
            .gu => if (self.planted) |f|
                try hip.tfq6.moeGuWith(self.rig.r, f, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, 1, self.layer.dims, .swiglu_plain, 0, 0, fl, self.rig.s.handle)
            else
                try hip.tfq6.moeGu(self.rig.r, self.fns, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, 1, self.layer.dims, .swiglu_plain, 0, 0, fl, self.rig.s.handle),
            .down => if (self.planted) |f|
                try hip.tfq6.moeDownWith(self.rig.r, f, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, fl, self.rig.s.handle)
            else
                try hip.tfq6.moeDown(self.rig.r, self.fns, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, fl, self.rig.s.handle),
        }
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *Case, out: []f64, mag: []f64) !void {
        const em = self.metas[0];
        const n = self.shape.n;
        const k = self.shape.k;
        const a = self.arena.allocator();
        const tmp_g = try a.alloc(f64, n);
        const tmp_u = try a.alloc(f64, n);
        const mag_g = try a.alloc(f64, n);
        const mag_u = try a.alloc(f64, n);
        for (0..self.out_pairs) |row| {
            const dst = out[row * n ..][0..n];
            const dm = mag[row * n ..][0..n];
            if (self.has_sentinel and row == self.shape.rows) {
                @memset(dst, 0);
                @memset(dm, 0);
                continue;
            }
            const xr = self.x_f32[row * k ..][0..k];
            switch (self.op) {
                .gu => {
                    try matvecA8Host(self.words[@intCast(em.gate_word_off)..], self.scales[em.gate_sc_off..], self.su_sv[em.gate_su_off..][0..k], self.su_sv[em.gate_sv_off..][0..n], xr, n, k, em.gate_rate_x2, .none, .sequential, tmp_g, mag_g);
                    try matvecA8Host(self.words[@intCast(em.up_word_off)..], self.scales[em.up_sc_off..], self.su_sv[em.up_su_off..][0..k], self.su_sv[em.up_sv_off..][0..n], xr, n, k, em.up_rate_x2, .none, .sequential, tmp_u, mag_u);
                    for (0..n) |i| {
                        const gv = tmp_g[i];
                        const uv = tmp_u[i];
                        const sig = 1.0 / (1.0 + @exp(-gv));
                        const silu = gv * sig;
                        const dsilu = sig * (1.0 + gv * (1.0 - sig));
                        dst[i] = silu * uv;
                        dm[i] = @max(@abs(dst[i]), @abs(dsilu * uv) * mag_g[i] + @abs(silu) * mag_u[i]);
                    }
                },
                .down => try matvecA8Host(self.words[@intCast(em.down_word_off)..], self.scales[em.down_sc_off..], self.su_sv[em.down_su_off..][0..k], self.su_sv[em.down_sv_off..][0..n], xr, n, k, em.down_rate_x2, .none, .sequential, dst, dm),
            }
        }
    }

    pub fn bounds(self: *Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.op != .gu) return;
        const spec = specOf(self.op, self.f32_io, self.is_ctl, self.is_batched, self.profile);
        const g_sum = c.gamma(@floatFromInt(depthOf(self.shape)), 0x1p-24);
        const out_u: f64 = if (self.f32_io) 0x1p-24 else 0x1p-8;
        const floor: f64 = if (self.f32_io) 0x1p-149 else 0x1p-133;
        for (allow, want, mag) |*l, w, m| {
            const work = g_sum * m + spec.ops * 0x1p-24 * @abs(w);
            l.* = work + out_u * (@abs(w) + work) + floor;
        }
    }

    pub fn simulate(self: *Case, accum: c.Accum, order: g.Order, out: []f64) !void {
        const em = self.metas[0];
        const n = self.shape.n;
        const k = self.shape.k;
        for (0..self.out_pairs) |row| {
            const dst = out[row * n ..][0..n];
            if (self.has_sentinel and row == self.shape.rows) {
                @memset(dst, 0);
                continue;
            }
            const xr = self.x_f32[row * k ..][0..k];
            try matvecA8Host(self.words[@intCast(em.down_word_off)..], self.scales[em.down_sc_off..], self.su_sv[em.down_su_off..][0..k], self.su_sv[em.down_sv_off..][0..n], xr, n, k, em.down_rate_x2, accum, order, dst, null);
        }
    }

    // Runs every row individually with nrows=1 as the bit-exact solo baseline for `replaces`.
    fn replacedHook(ctx: *anyopaque) anyerror![]const u8 {
        const self: *Case = @ptrCast(@alignCast(ctx));
        const a = self.arena.allocator();
        const elem_sz: usize = if (self.f32_io) 4 else 2;
        const total_bytes = self.out_pairs * self.shape.n * elem_sz;
        const solo_items = try a.alloc(i32, self.shape.rows * 3);
        for (0..self.shape.rows) |i| {
            solo_items[3 * i] = 0;
            solo_items[3 * i + 1] = @intCast(i);
            solo_items[3 * i + 2] = 1;
        }
        const d_solo = try self.rig.input(std.mem.sliceAsBytes(solo_items));
        const d_out = try self.rig.scratch(total_bytes);
        const fl: hip.tfq6.Flags = .{ .in_f32 = self.f32_io, .out_f32 = self.f32_io };
        switch (self.op) {
            .gu => try hip.tfq6.moeGu(self.rig.r, self.fns, self.layer, self.dx, d_solo, self.dmembers, d_out, self.shape.rows, 1, self.layer.dims, .swiglu_plain, 0, 0, fl, self.rig.s.handle),
            .down => try hip.tfq6.moeDown(self.rig.r, self.fns, self.layer, self.dx, d_solo, self.dmembers, d_out, self.shape.rows, fl, self.rig.s.handle),
        }
        return try a.dupe(u8, try self.rig.bytes(d_out, total_bytes));
    }
};
