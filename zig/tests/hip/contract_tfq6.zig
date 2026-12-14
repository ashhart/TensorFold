//! Exact byte-for-byte TFQ v6 wave32 MoE contract (A16 and A8 groups, batched == solo, and S_u/S_v controls).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_tfq6_ref.zig");
const matrix = @import("contract_tfq6_matrix.zig");
const held = @import("contract_tfq6_held.zig");
const fused = @import("contract_tfq6_fused.zig");

const tfq6 = core.tfq6_format;
const c = core.contract.spec;
const g = core.contract.gates;

pub const nan_rule = "every output matches the exact A16/A8 host reference byte for byte (canonical NaN 0x7fc0/0x7fc00000)";

/// The `tfq6` contract entry (contract_families.zig): A16 and A8 gate+up/down (bf16/f32), batched==solo, and controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var mod = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.tfq6)]);
    defer mod.unload();
    var fns = try hip.tfq6.Fns.load(mod);
    fns.has_wmma = if (hip.Caps.of(hip.kernels.arch)) |caps| caps.matrix != .none else false;
    var ctl_mod = try hip.Module.load(&r, &controls.bytes);
    defer ctl_mod.unload();
    const ctl_gu_a16 = try ctl_mod.function("tf_ctl_tfq6_moe_gu_a16_omit_su");
    const ctl_down_a16 = try ctl_mod.function("tf_ctl_tfq6_moe_down_a16_omit_sv");
    const ctl_gu_a8 = try ctl_mod.function("tf_ctl_tfq6_moe_gu_omit_su");
    const ctl_down_a8 = try ctl_mod.function("tf_ctl_tfq6_moe_down_omit_sv");

    var cases = [_]Case{
        // A16 exact byte-for-byte + batched == solo
        Case.init(a, &r, s, fns, null, .gu, false, false, false, false, profile),
        Case.init(a, &r, s, fns, null, .gu, false, true, false, false, profile),
        Case.init(a, &r, s, fns, null, .gu, false, false, false, true, profile),
        Case.init(a, &r, s, fns, null, .gu, false, true, false, true, profile),
        Case.init(a, &r, s, fns, null, .down, false, false, false, false, profile),
        Case.init(a, &r, s, fns, null, .down, false, true, false, false, profile),
        Case.init(a, &r, s, fns, null, .down, false, false, false, true, profile),
        Case.init(a, &r, s, fns, null, .down, false, true, false, true, profile),
        // A8 exact byte-for-byte + batched == solo
        Case.init(a, &r, s, fns, null, .gu, true, false, false, false, profile),
        Case.init(a, &r, s, fns, null, .gu, true, true, false, false, profile),
        Case.init(a, &r, s, fns, null, .gu, true, false, false, true, profile),
        Case.init(a, &r, s, fns, null, .gu, true, true, false, true, profile),
        Case.init(a, &r, s, fns, null, .down, true, false, false, false, profile),
        Case.init(a, &r, s, fns, null, .down, true, true, false, false, profile),
        Case.init(a, &r, s, fns, null, .down, true, false, false, true, profile),
        Case.init(a, &r, s, fns, null, .down, true, true, false, true, profile),
        // Planted S_u / S_v calibration controls (both A16 and A8)
        Case.init(a, &r, s, fns, ctl_gu_a16, .gu, false, true, true, false, profile),
        Case.init(a, &r, s, fns, ctl_down_a16, .down, false, true, true, false, profile),
        Case.init(a, &r, s, fns, ctl_gu_a8, .gu, true, true, true, false, profile),
        Case.init(a, &r, s, fns, ctl_down_a8, .down, true, true, true, false, profile),
    };
    defer for (&cases) |*x| x.deinit();
    var old_mod = try hip.Module.load(&r, &controls.tfq6_old);
    defer old_mod.unload();
    // each scalar A8 symbol by name, bf16 and fp32, aligned and offset weights, then its planted control
    var scalar: [matrix.symbols.len * 5]Case = undefined;
    inline for (matrix.symbols, 0..) |sym, i| {
        const f = @field(fns, sym.name["tf_tfq6_".len..]);
        const old = try old_mod.function(sym.old);
        inline for (0..4) |j| scalar[i * 5 + j] = held.case(a, &r, s, fns, f, old, sym, j % 2 == 1, j >= 2, false, profile);
        scalar[i * 5 + 4] = held.case(a, &r, s, fns, try ctl_mod.function(sym.control), old, sym, false, false, true, profile);
    }
    defer for (&scalar) |*x| x.deinit();
    var list: [cases.len + scalar.len]g.Kernel = undefined;
    for (&cases, list[0..cases.len]) |*x, *k| k.* = x.kernel();
    for (&scalar, list[cases.len..]) |*x, *k| k.* = x.kernel();
    var t: g.Tally = .{};
    try g.runAll(a, &list, 0x7466, &t);
    if (fns.has_wmma) {
        var bf = Case.init(a, &r, s, fns, null, .gu, true, false, false, false, profile);
        defer bf.deinit();
        var fp = Case.init(a, &r, s, fns, null, .gu, true, true, false, false, profile);
        defer fp.deinit();
        const pipeline = [_]g.Kernel{ fused.kernel(&bf), fused.kernel(&fp) };
        try g.runAll(a, &pipeline, 0x7632, &t);
    }
    return t;
}

const Op = matrix.Op;

const smoke_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 256, .k = 256 },
    .{ .rows = 11, .n = 128, .k = 512 },
};

// 12 served shapes so full deterministically covers every rate 3..12 plus fused same_su m=1 (9,9) and (10,12).
const full_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 2, .n = 128, .k = 256 },
    .{ .rows = 1, .n = 256, .k = 512 },
    .{ .rows = 4, .n = 256, .k = 512 },
    .{ .rows = 8, .n = 128, .k = 256 },
    .{ .rows = 9, .n = 128, .k = 256 },
    .{ .rows = 11, .n = 256, .k = 512 },
    .{ .rows = 3, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 512, .k = 2048 },
    .{ .rows = 1, .n = 256, .k = 1024 },
    .{ .rows = 1, .n = 256, .k = 1536 },
};

const batched_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 128, .k = 256 },
    .{ .rows = 9, .n = 128, .k = 256 },
    .{ .rows = 11, .n = 256, .k = 512 },
};

const control_shapes = [_]c.Shape{.{ .rows = 2, .n = 128, .k = 256 }};

pub fn depthOf(s: c.Shape) usize {
    return (s.k / 128) + 8;
}

fn nameOf(op: Op, prefers_a8: bool, f32_io: bool, is_ctl: bool, is_batched: bool) []const u8 {
    return switch (op) {
        .gu => if (is_ctl) (if (prefers_a8) "control: tfq6 moe_gu_a8 omits S_u calibration" else "control: tfq6 moe_gu_a16 omits S_u calibration") else if (is_batched) (if (prefers_a8) (if (f32_io) "hip tfq6 moe_gu_a8 batched == solo (f32)" else "hip tfq6 moe_gu_a8 batched == solo (bf16)") else (if (f32_io) "hip tfq6 moe_gu_a16 batched == solo (f32)" else "hip tfq6 moe_gu_a16 batched == solo (bf16)")) else (if (prefers_a8) (if (f32_io) "hip tfq6 moe_gu_a8 (f32)" else "hip tfq6 moe_gu_a8 (bf16)") else (if (f32_io) "hip tfq6 moe_gu_a16 (f32)" else "hip tfq6 moe_gu_a16 (bf16)")),
        .down => if (is_ctl) (if (prefers_a8) "control: tfq6 moe_down_a8 omits S_v calibration" else "control: tfq6 moe_down_a16 omits S_v calibration") else if (is_batched) (if (prefers_a8) (if (f32_io) "hip tfq6 moe_down_a8 batched == solo (f32)" else "hip tfq6 moe_down_a8 batched == solo (bf16)") else (if (f32_io) "hip tfq6 moe_down_a16 batched == solo (f32)" else "hip tfq6 moe_down_a16 batched == solo (bf16)")) else (if (prefers_a8) (if (f32_io) "hip tfq6 moe_down_a8 (f32)" else "hip tfq6 moe_down_a8 (bf16)") else (if (f32_io) "hip tfq6 moe_down_a16 (f32)" else "hip tfq6 moe_down_a16 (bf16)")),
    };
}

fn specOf(op: Op, prefers_a8: bool, f32_io: bool, is_ctl: bool, is_batched: bool, profile: Profile) c.Spec {
    const served: []const c.Shape = if (is_ctl) &control_shapes else if (is_batched) &batched_shapes else if (profile == .smoke) &smoke_shapes else &full_shapes;
    const rep: ?[]const u8 = if (!is_batched) null else switch (op) {
        .gu => if (prefers_a8) "tf_tfq6_moe_gu_a8 solo (nrows=1)" else "tf_tfq6_moe_gu_a16 solo (nrows=1)",
        .down => if (prefers_a8) "tf_tfq6_moe_down_a8 solo (nrows=1)" else "tf_tfq6_moe_down_a16 solo (nrows=1)",
    };
    return .{
        .name = nameOf(op, prefers_a8, f32_io, is_ctl, is_batched),
        .accum = if (is_ctl or is_batched) .none else .f32,
        .depth = depthOf,
        .ops = if (op == .gu) 24 else 16,
        .out = if (f32_io) .f32 else .bf16,
        .replaces = rep,
        .nan = if (is_batched) .propagate else .{ .stated = nan_rule },
        .served = served,
    };
}

pub const Case = struct {
    rig: Rig,
    fns: hip.tfq6.Fns,
    planted: ?hip.Function,
    op: Op,
    prefers_a8: bool,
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
    x_div: u32 = 1,
    act_mode: tfq6.MoeActMode = .swiglu_plain,
    param0: f32 = 0,
    param1: f32 = 0,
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
    want_bytes: []u8 = &.{},
    msg: [256]u8 = undefined,
    /// Main's kernel for the symbol: outputs must equal its bytes too, and only its for a control.
    old: ?hip.Function = null,
    /// One item over every row, so strips split as the matrix plans; `pad` u32 words before the weights.
    one_item: bool = false,
    pad: usize = 0,
    spec: ?c.Spec = null,
    pipeline: ?fused.Scratch = null,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, fns: hip.tfq6.Fns, planted: ?hip.Function, op: Op, prefers_a8: bool, f32_io: bool, is_ctl: bool, is_batched: bool, profile: Profile) Case {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .fns = fns, .planted = planted, .op = op, .prefers_a8 = prefers_a8, .f32_io = f32_io, .is_ctl = is_ctl, .is_batched = is_batched, .profile = profile, .arena = .init(a) };
    }

    fn deinit(self: *Case) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    const vt_exact: g.VTable = blk: {
        var v = g.hooks(Case);
        v.release = releaseHook;
        v.check = checkHook;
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
        self.want_bytes = &.{};
        _ = self.arena.reset(.free_all);
    }

    fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = self.spec orelse specOf(self.op, self.prefers_a8, self.f32_io, self.is_ctl, self.is_batched, self.profile),
            .ctx = self,
            .vt = if (self.is_batched) &vt_rep else &vt_exact,
            .control = if (self.is_ctl) .shapes else null,
        };
    }

    pub fn count(self: *const Case) usize {
        // A composed gate/up and down projection returns to the input width.
        return self.out_pairs * (if (self.pipeline != null) self.shape.k else self.shape.n);
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or (s.n & 127) != 0 or (s.k & 127) != 0) return false;
        self.rig.reset();
        self.want_bytes = &.{};
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = s;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const smoke_rates = [_]u32{ 7, 9, 12 };
        const idx_r: usize = @intCast(seed % 10);
        const fused_r9 = fill == .random and self.profile == .full and s.rows == 1 and s.n == 256 and s.k == 1024;
        const fused_hi = fill == .random and self.profile == .full and s.rows == 1 and s.n == 256 and s.k == 1536;
        self.rate_g = if (fill == .stress) 7 else if (fused_r9) 9 else if (fused_hi) 10 else if (self.profile == .smoke) smoke_rates[idx_r % 3] else @intCast(3 + idx_r);
        self.rate_u = if (fill == .stress) 7 else if (fused_r9) 9 else if (fused_hi) 12 else if (self.profile == .smoke) smoke_rates[(idx_r + 1) % 3] else @intCast(3 + ((idx_r + 3) % 10));
        self.rate_d = if (fill == .stress) 7 else if (fused_r9) 9 else if (fused_hi) 10 else if (self.profile == .smoke) smoke_rates[(idx_r + 2) % 3] else @intCast(3 + ((idx_r + 5) % 10));
        self.same_su = if (fused_r9 or fused_hi) true else (seed & 1) == 0;
        self.has_sentinel = self.op == .down and fill == .random and !self.is_ctl and !self.is_batched;
        const multi_exp = fill == .random and !self.is_ctl and !self.is_batched and !self.one_item and s.rows >= 2;
        self.x_div = if (self.op == .gu and multi_exp) 2 else 1;
        self.act_mode = .swiglu_plain;
        self.param0 = 0;
        self.param1 = 0;
        if (self.op == .gu and !self.is_ctl and fill != .stress) {
            if ((fill == .nonfinite and self.f32_io) or (fill == .random and (seed % 3) == 1)) {
                self.act_mode = .swiglu_clamp;
                self.param0 = 6.0;
            } else if (fill == .random and (seed % 3) == 2) {
                self.act_mode = .swiglu_softcap;
                self.param0 = 10.0;
                self.param1 = 10.0;
            }
        }

        const dims: usize = if (self.op == .gu) s.k else s.n;
        const inter: usize = if (self.op == .gu) s.n else s.k;
        const n_experts: usize = 2;
        self.out_pairs = s.rows + @as(usize, @intFromBool(self.has_sentinel));
        const x_rows: usize = (self.out_pairs + self.x_div - 1) / self.x_div;

        const nbc_k = s.k / 128;
        self.x_f32 = try a.alloc(f32, x_rows * s.k);
        for (self.x_f32, 0..) |*v, i| {
            if (fill == .stress) {
                const col = i % s.k;
                const bc = col / 128;
                const mag_x: f32 = if (self.prefers_a8) (if ((col & 1) == 0) 1.0 else 0.984375) else 1.265625;
                const basis: f32 = if ((col & 8) == 0) -mag_x else mag_x;
                const raw: f32 = if (bc == 0 or bc == 1) basis else if (bc + 1 == nbc_k) -basis else 0.0;
                v.* = if (self.f32_io) raw else c.fromBf16(c.toBf16(raw));
            } else {
                const raw = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                v.* = if (self.f32_io) raw else c.fromBf16(c.toBf16(raw));
            }
        }
        if (fill == .nonfinite and self.x_f32.len > 0) {
            self.x_f32[0] = std.math.nan(f32);
            if (x_rows > 1) self.x_f32[s.k] = std.math.inf(f32);
            if (x_rows > 2) self.x_f32[2 * s.k] = -std.math.inf(f32);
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

        self.words = try a.alloc(u32, self.pad + n_experts * (wg_n + wu_n + wd_n));
        for (self.words) |*w| w.* = rng.int(u32);
        self.scales = try a.alloc(u16, n_experts * (sc_gu * 2 + sc_d));
        for (self.scales) |*sc| {
            const f: f16 = @as(f16, 0.0625) + @as(f16, @floatFromInt(rng.uintLessThan(u8, 4))) * 0.03125;
            sc.* = @bitCast(f);
        }
        if (fill == .stress) {
            // Rate 7 with tw[0..11]=0, tw[12..27]=0xFFFFFFFF gives w=-21 at cols 8..9; 1.25*0.1=2^-3.
            const rp = try tfq6.rateSpec(7);
            const wt: usize = rp.w_tot;
            const bw: usize = rp.block128Words();
            const nbr_s = s.n / 128;
            const sc_big: u16 = @bitCast(@as(f16, 20.0));
            const sc_mid: u16 = @bitCast(@as(f16, 1.25 / 256.0));
            const MatOff = struct { w: usize, sc: usize };
            const down_mats = [_]MatOff{.{ .w = wg_n + wu_n, .sc = sc_gu * 2 }};
            const gu_mats = [_]MatOff{ .{ .w = 0, .sc = 0 }, .{ .w = wg_n, .sc = sc_gu } };
            const mats: []const MatOff = if (self.op == .down) &down_mats else &gu_mats;
            for (mats) |m| {
                for (0..nbr_s) |br| for (0..nbc_k) |bc| {
                    const blk = self.words[self.pad + m.w + (br * nbc_k + bc) * bw ..][0..bw];
                    for (0..64) |ti| {
                        @memset(blk[ti * wt ..][0..12], 0);
                        @memset(blk[ti * wt + 12 ..][0..16], 0xFFFFFFFF);
                    }
                    self.scales[m.sc + br * nbc_k + bc] = if (bc == 0 or bc + 1 == nbc_k) sc_big else sc_mid;
                };
            }
        }

        const cal_vals = [_]f16{ 0.5, 2.0, 0.25, 1.5, 0.75, 4.0, 0.125, 1.0 };
        const stress_su: f16 = if (self.prefers_a8) 1.111328125 else 1.580078125;
        const su_sv_len = n_experts * (dims * 2 + inter * 3 + dims);
        self.su_sv = try a.alloc(u16, su_sv_len);
        for (self.su_sv, 0..) |*v, i| {
            v.* = @bitCast(if (fill == .stress) stress_su else cal_vals[(i * 3 + (i / 128) * 5 + 1) % cal_vals.len]);
        }

        self.metas = try a.alloc(tfq6.ExpertMeta, n_experts);
        var w_off: u64 = self.pad;
        var s_off: u32 = 0;
        var c_off: u32 = 0;
        const a8_flag: u32 = if (self.prefers_a8) 64 else 0;
        for (self.metas) |*em| {
            const g_su = c_off;
            c_off += @intCast(dims);
            const u_su = if (self.same_su) g_su else blk: {
                const o = c_off;
                c_off += @intCast(dims);
                break :blk o;
            };
            const g_sv = c_off;
            const u_sv = g_sv + @as(u32, @intCast(inter));
            const d_su = u_sv + @as(u32, @intCast(inter));
            const d_sv = d_su + @as(u32, @intCast(inter));
            c_off = d_sv + @as(u32, @intCast(dims));
            em.* = .{ .gate_word_off = w_off, .up_word_off = w_off + wg_n, .down_word_off = w_off + wg_n + wu_n, .gate_sc_off = s_off, .up_sc_off = s_off + @as(u32, @intCast(sc_gu)), .down_sc_off = s_off + @as(u32, @intCast(sc_gu * 2)), .gate_su_off = g_su, .gate_sv_off = g_sv, .up_su_off = u_su, .up_sv_off = u_sv, .down_su_off = d_su, .down_sv_off = d_sv, .gate_rate_x2 = self.rate_g, .up_rate_x2 = self.rate_u, .down_rate_x2 = self.rate_d, .flags = 1 | 2 | 4 | 8 | 16 | 32 | a8_flag };
            w_off += wg_n + wu_n + wd_n;
            s_off += @intCast(sc_gu * 2 + sc_d);
        }

        const n_valid_items: usize = if (multi_exp) 2 else 1;
        const n_items: usize = n_valid_items + @as(usize, @intFromBool(self.has_sentinel));
        self.items = try a.alloc(i32, n_items * 3);
        self.members = try a.alloc(i32, self.out_pairs);
        if (multi_exp) {
            const r0 = s.rows / 2;
            @memcpy(self.items[0..6], &[_]i32{ 0, 0, @intCast(r0), 1, @intCast(r0), @intCast(s.rows - r0) });
            for (0..s.rows) |i| self.members[i] = @intCast(s.rows - 1 - i);
        } else {
            @memcpy(self.items[0..3], &[_]i32{ 0, 0, @intCast(s.rows) });
            for (0..s.rows) |i| self.members[i] = @intCast(i);
        }
        if (self.has_sentinel) {
            @memcpy(self.items[n_valid_items * 3 ..][0..3], &[_]i32{ -1, @intCast(s.rows), 1 });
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
            .prefers_a8 = self.prefers_a8,
        };
        self.ditems = try self.rig.input(std.mem.sliceAsBytes(self.items));
        self.dmembers = try self.rig.input(std.mem.sliceAsBytes(self.members));
        const elem_sz: usize = if (self.f32_io) 4 else 2;
        self.dout = try self.rig.output(self.count() * elem_sz);
        return true;
    }

    pub fn run(self: *Case) !void {
        const fl: hip.tfq6.Flags = .{ .in_f32 = self.f32_io, .out_f32 = self.f32_io };
        const n_items = self.items.len / 3;
        switch (self.op) {
            .gu => if (self.planted) |f|
                try hip.tfq6.moeGuWith(self.rig.r, f, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, self.x_div, self.layer.dims, self.act_mode, self.param0, self.param1, fl, self.rig.s.handle)
            else
                try hip.tfq6.moeGu(self.rig.r, self.fns, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, self.x_div, self.layer.dims, self.act_mode, self.param0, self.param1, fl, self.rig.s.handle),
            .down => if (self.planted) |f|
                try hip.tfq6.moeDownWith(self.rig.r, f, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, fl, self.rig.s.handle)
            else
                try hip.tfq6.moeDown(self.rig.r, self.fns, self.layer, self.dx, self.ditems, self.dmembers, self.dout, n_items, fl, self.rig.s.handle),
        }
        try self.rig.s.synchronize();
    }

    fn expectedBytes(self: *Case) ![]const u8 {
        const elem_sz: usize = if (self.f32_io) 4 else 2;
        const total = self.count() * elem_sz;
        if (self.want_bytes.len == total) return self.want_bytes;
        const a = self.arena.allocator();
        const n = self.shape.n;
        const k = self.shape.k;
        const vals = try a.alloc(f32, self.count());
        const tmp_g = try a.alloc(f32, n);
        const tmp_u = try a.alloc(f32, n);
        const n_items = self.items.len / 3;
        for (0..n_items) |it| {
            const eid = self.items[3 * it];
            const first: usize = @intCast(self.items[3 * it + 1]);
            const nrows: usize = @intCast(self.items[3 * it + 2]);
            for (0..nrows) |m| {
                const pair: usize = @intCast(self.members[first + m]);
                const dst = vals[pair * n ..][0..n];
                if (eid < 0) {
                    @memset(dst, 0.0);
                    continue;
                }
                const em = self.metas[@intCast(eid)];
                const xr = self.x_f32[(pair / self.x_div) * k ..][0..k];
                switch (self.op) {
                    .gu => {
                        try ref.matvecExactF32(a, self.words[@intCast(em.gate_word_off)..], self.scales[em.gate_sc_off..], self.su_sv[em.gate_su_off..][0..k], self.su_sv[em.gate_sv_off..][0..n], xr, n, k, em.gate_rate_x2, self.prefers_a8, tmp_g);
                        try ref.matvecExactF32(a, self.words[@intCast(em.up_word_off)..], self.scales[em.up_sc_off..], self.su_sv[em.up_su_off..][0..k], self.su_sv[em.up_sv_off..][0..n], xr, n, k, em.up_rate_x2, self.prefers_a8, tmp_u);
                        for (0..n) |i| dst[i] = ref.activateF32(tmp_g[i], tmp_u[i], self.act_mode, self.param0, self.param1);
                    },
                    .down => try ref.matvecExactF32(a, self.words[@intCast(em.down_word_off)..], self.scales[em.down_sc_off..], self.su_sv[em.down_su_off..][0..k], self.su_sv[em.down_sv_off..][0..n], xr, n, k, em.down_rate_x2, self.prefers_a8, dst),
                }
            }
        }
        const bytes = try a.alloc(u8, total);
        if (self.f32_io) {
            for (vals, 0..) |v, i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], ref.canonicalF32Bits(v), .little);
        } else {
            for (vals, 0..) |v, i| std.mem.writeInt(u16, bytes[2 * i ..][0..2], ref.f32ToBf16Bits(v), .little);
        }
        self.want_bytes = bytes;
        return bytes;
    }

    pub fn reference(self: *Case, out: []f64, mag: []f64) !void {
        const want = try self.expectedBytes();
        const elem: c.Elem = if (self.f32_io) .f32 else .bf16;
        for (out, mag, 0..) |*o, *m, i| {
            o.* = c.read(elem, want, i);
            m.* = @abs(o.*);
        }
    }

    pub fn simulate(self: *Case, accum: c.Accum, order: g.Order, out: []f64) !void {
        const n = self.shape.n;
        const k = self.shape.k;
        const a = self.arena.allocator();
        const tmp_g = try a.alloc(f64, n);
        const tmp_u = try a.alloc(f64, n);
        const n_items = self.items.len / 3;
        for (0..n_items) |it| {
            const eid = self.items[3 * it];
            const first: usize = @intCast(self.items[3 * it + 1]);
            const nrows: usize = @intCast(self.items[3 * it + 2]);
            for (0..nrows) |m| {
                const pair: usize = @intCast(self.members[first + m]);
                const dst = out[pair * n ..][0..n];
                if (eid < 0) {
                    @memset(dst, 0);
                    continue;
                }
                const em = self.metas[@intCast(eid)];
                const xr = self.x_f32[(pair / self.x_div) * k ..][0..k];
                switch (self.op) {
                    .gu => {
                        try ref.matvecSimOrder(a, self.words[@intCast(em.gate_word_off)..], self.scales[em.gate_sc_off..], self.su_sv[em.gate_su_off..][0..k], self.su_sv[em.gate_sv_off..][0..n], xr, n, k, em.gate_rate_x2, self.prefers_a8, accum, order, tmp_g);
                        try ref.matvecSimOrder(a, self.words[@intCast(em.up_word_off)..], self.scales[em.up_sc_off..], self.su_sv[em.up_su_off..][0..k], self.su_sv[em.up_sv_off..][0..n], xr, n, k, em.up_rate_x2, self.prefers_a8, accum, order, tmp_u);
                        for (0..n) |i| dst[i] = @floatCast(ref.activateF32(@floatCast(tmp_g[i]), @floatCast(tmp_u[i]), self.act_mode, self.param0, self.param1));
                    },
                    .down => try ref.matvecSimOrder(a, self.words[@intCast(em.down_word_off)..], self.scales[em.down_sc_off..], self.su_sv[em.down_su_off..][0..k], self.su_sv[em.down_sv_off..][0..n], xr, n, k, em.down_rate_x2, self.prefers_a8, accum, order, dst),
                }
            }
        }
    }

    /// Main's kernel on the same inputs into a poisoned scratch: the first byte the output differs from it at.
    fn oldDiffers(self: *Case, f: hip.Function) !?[]const u8 {
        const a = self.arena.allocator();
        const len = self.count() * @as(usize, if (self.f32_io) 4 else 2);
        const poison = try a.alloc(u8, len);
        @memset(poison, 0xff);
        const out = self.dout;
        const kernel_fn = self.planted;
        defer self.dout = out;
        defer self.planted = kernel_fn;
        self.dout = try self.rig.scratch(len);
        try self.rig.put(self.dout, poison);
        self.planted = f;
        try self.run();
        const old = try a.dupe(u8, try self.rig.bytes(self.dout, len));
        const got = try self.rig.outputBytes();
        const at = std.mem.indexOfDiff(u8, got, old) orelse return null;
        return std.fmt.bufPrint(&self.msg, "byte {d} is 0x{x:0>2}, main's kernel gives 0x{x:0>2}", .{ at, got[at], old[at] }) catch "bytes differ from main's kernel";
    }

    fn checkHook(ctx: *anyopaque, at: g.Gate) anyerror!?[]const u8 {
        const self: *Case = @ptrCast(@alignCast(ctx));
        if (self.old) |f| {
            if (try self.oldDiffers(f)) |why| return why;
            if (self.is_ctl) return null;
        }
        const want = try self.expectedBytes();
        const got = try self.rig.outputBytes();
        if (got.len != want.len) return "output byte length mismatch";
        const n = self.count();
        var nonfinite: usize = 0;
        if (self.f32_io) {
            for (0..n) |i| {
                const w = std.mem.readInt(u32, want[4 * i ..][0..4], .little);
                const v = std.mem.readInt(u32, got[4 * i ..][0..4], .little);
                if (!std.math.isFinite(@as(f32, @bitCast(w)))) nonfinite += 1;
                if (v != w) {
                    return std.fmt.bufPrint(&self.msg, "output {d} (row {d}, col {d}) is 0x{x:0>8}, host exact gives 0x{x:0>8}", .{ i, i / self.shape.n, i % self.shape.n, v, w }) catch "output differs";
                }
            }
        } else {
            for (0..n) |i| {
                const w = std.mem.readInt(u16, want[2 * i ..][0..2], .little);
                const v = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
                if (!std.math.isFinite(ref.bf16ToF32(w))) nonfinite += 1;
                if (v != w) {
                    return std.fmt.bufPrint(&self.msg, "output {d} (row {d}, col {d}) is 0x{x:0>4}, host exact gives 0x{x:0>4}", .{ i, i / self.shape.n, i % self.shape.n, v, w }) catch "output differs";
                }
            }
        }
        if (at == .nonfinite and (nonfinite == 0 or nonfinite == n)) {
            return "planted non-finite inputs give no mix of non-finite and finite outputs";
        }
        return null;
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
            .gu => try hip.tfq6.moeGu(self.rig.r, self.fns, self.layer, self.dx, d_solo, self.dmembers, d_out, self.shape.rows, self.x_div, self.layer.dims, self.act_mode, self.param0, self.param1, fl, self.rig.s.handle),
            .down => try hip.tfq6.moeDown(self.rig.r, self.fns, self.layer, self.dx, d_solo, self.dmembers, d_out, self.shape.rows, fl, self.rig.s.handle),
        }
        return try a.dupe(u8, try self.rig.bytes(d_out, total_bytes));
    }
};
