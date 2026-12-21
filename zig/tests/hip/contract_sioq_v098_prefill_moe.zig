//! HIP kernel contract suite for SiOQ v0.9.8 WMMA prefill and routed HSQ4 MoE kernels.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_sioq_v098_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum { hi6_pre, unif_pre, hsq4_pre, hsq4_pre_blk, moe_gu, moe_down, moe_gu_wmma, moe_down_wmma };
const Fault = enum { none, drop_last_block };
const Entry = struct { kind: Kind, fault: Fault = .none, name: []const u8 };

const entries = [_]Entry{
    .{ .kind = .hi6_pre, .name = "hip sioq_v098 tf_hip_sioq_hi6_lut64_prefill" },
    .{ .kind = .hi6_pre, .fault = .drop_last_block, .name = "control: hip sioq_hi6_lut64_prefill drops last block" },
    .{ .kind = .unif_pre, .name = "hip sioq_v098 tf_hip_sioq_hi6_unif_prefill" },
    .{ .kind = .unif_pre, .fault = .drop_last_block, .name = "control: hip sioq_hi6_unif_prefill drops last block" },
    .{ .kind = .hsq4_pre, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_prefill" },
    .{ .kind = .hsq4_pre, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_prefill drops last block" },
    .{ .kind = .hsq4_pre_blk, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_prefill_blk128" },
    .{ .kind = .hsq4_pre_blk, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_prefill_blk128 drops last block" },
    .{ .kind = .moe_gu, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_moe_gu_silu" },
    .{ .kind = .moe_gu, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_moe_gu_silu drops last block" },
    .{ .kind = .moe_down, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_moe_down" },
    .{ .kind = .moe_down, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_moe_down drops last block" },
    .{ .kind = .moe_gu_wmma, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_moe_gu_silu_wmma" },
    .{ .kind = .moe_gu_wmma, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_moe_gu_silu_wmma drops last block" },
    .{ .kind = .moe_down_wmma, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_moe_down_wmma" },
    .{ .kind = .moe_down_wmma, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_moe_down_wmma drops last block" },
};

const pre_shapes = [_]c.Shape{ .{ .rows = 16, .n = 32, .k = 128 }, .{ .rows = 129, .n = 131, .k = 512 } };
const moe_shapes = [_]c.Shape{ .{ .rows = 6, .n = 9, .k = 128 }, .{ .rows = 17, .n = 65, .k = 256 } };

const Fns = struct {
    hi6_pre: hip.Function,
    unif_pre: hip.Function,
    hsq4_pre: hip.Function,
    hsq4_pre_blk: hip.Function,
    moe_gu: hip.Function,
    moe_down: hip.Function,
    moe_gu_wmma: hip.Function,
    moe_down_wmma: hip.Function,
};

const Case = struct {
    rig: Rig,
    fns: Fns,
    entry: Entry,
    shape: c.Shape = .{ .rows = 16, .n = 32, .k = 128 },
    in0: u64 = 0,
    in1: u64 = 0,
    in2: u64 = 0,
    in3: u64 = 0,
    in4: u64 = 0,
    in5: u64 = 0,
    out0: u64 = 0,
    num_items: u32 = 0,
    want_f32: []f32 = &.{},
    terms: []f64 = &.{},

    const vtable = g.hooks(Case);

    fn isMoE(self: *const Case) bool {
        return switch (self.entry.kind) {
            .moe_gu, .moe_down, .moe_gu_wmma, .moe_down_wmma => true,
            else => false,
        };
    }
    fn isGu(self: *const Case) bool {
        return self.entry.kind == .moe_gu or self.entry.kind == .moe_gu_wmma;
    }
    fn isBlkPre(self: *const Case) bool {
        return self.entry.kind == .hi6_pre or self.entry.kind == .unif_pre or self.entry.kind == .hsq4_pre_blk;
    }
    fn spec(self: *const Case) c.Spec {
        const is_moe = self.isMoE();
        const is_wmma = !is_moe or self.entry.kind == .moe_gu_wmma or self.entry.kind == .moe_down_wmma;
        const n_tile: usize = if (!is_moe or self.entry.kind == .moe_down_wmma) 128 else if (self.entry.kind == .moe_gu_wmma) 64 else 4;
        return .{
            .name = self.entry.name,
            .accum = if (self.isBlkPre()) .f32 else .none,
            .depth = if (self.isBlkPre()) ref.k128Depth else ref.noDepth,
            .out = .f32,
            .nan = .{ .stated = if (self.isGu())
                "NaN, +Inf, and -Inf propagate per IEEE FP32; invalid MoE experts write 0; silu(g)*u within 2 f32 ULPs"
            else if (is_moe)
                "NaN, +Inf, and -Inf propagate per IEEE FP32; invalid MoE experts write 0"
            else
                "NaN, +Inf, and -Inf propagate per IEEE FP32; finite outputs match bit-exact" },
            .tiles = .{
                .{ .size = if (!is_moe) 128 else if (is_wmma) 64 else 8, .step = 1, .min = 1 },
                .{ .size = n_tile, .step = 1, .min = 1 },
                .{ .size = 128, .step = 128, .min = 128 },
            },
            .served = if (is_moe) &moe_shapes else &pre_shapes,
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "blk128 FP32 sums stay exact while FP16/BF16 miss" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vtable, .control = if (self.entry.fault == .none) null else .shapes };
    }

    fn freeHost(self: *Case) void {
        inline for (.{ "want_f32", "terms" }) |f| {
            if (@field(self, f).len > 0) self.rig.a.free(@field(self, f));
            @field(self, f) = &.{};
        }
    }

    fn deinit(self: *Case) void {
        self.freeHost();
        self.rig.deinit();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.freeHost();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        if (k == 0 or (k & 127) != 0) return false;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 43 +% n *% 29 +% k);
        const rnd = prng.random();
        const nb = k / 128;
        if (!self.isMoE()) {
            const is_hi6 = self.entry.kind == .hi6_pre or self.entry.kind == .unif_pre;
            const use_lut = self.entry.kind == .hi6_pre;
            const is_blk = self.isBlkPre();
            const act = try a.alloc(i8, m * k);
            defer a.free(act);
            const asc = try a.alloc(f32, if (is_blk) m * nb else m);
            defer a.free(asc);
            if (is_hi6) {
                const lo_b = k / 2;
                const row_b = lo_b + k / 4;
                const codes = try a.alloc(u8, n * row_b);
                defer a.free(codes);
                const hdr: usize = if (use_lut) 64 else 0;
                const sp = try a.alloc(u8, hdr + n * nb * 2);
                defer a.free(sp);
                var lut: [64]i8 = undefined;
                if (fill == .stress) {
                    for (&lut) |*v| v.* = 1;
                    @memset(codes, if (use_lut) 0 else 0x11);
                } else {
                    for (&lut, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i)) * 3 - 96);
                    for (codes) |*v| v.* = rnd.int(u8);
                }
                if (use_lut) for (lut, 0..) |v, i| {
                    sp[i] = @bitCast(v);
                };
                for (0..m) |r| for (0..nb) |kb| {
                    const av: i8 = if (fill == .stress) (if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1) else 0;
                    for (0..128) |j| act[r * k + kb * 128 + j] = if (fill == .stress) av else rnd.intRangeAtMost(i8, -32, 32);
                    asc[r * nb + kb] = if (fill == .stress) (if (kb == 0 or kb + 1 == nb) 256.0 else 1.0) else 0.25;
                };
                if (fill == .nonfinite and m >= 3) {
                    asc[0] = std.math.nan(f32);
                    asc[nb] = std.math.inf(f32);
                    asc[2 * nb] = -std.math.inf(f32);
                }
                for (0..n * nb) |i| std.mem.writeInt(u16, sp[hdr + i * 2 ..][0..2], ref.f32ToF16(if (fill == .stress) 1.0 else 0.125), .little);
                self.want_f32 = try a.alloc(f32, m * n);
                self.terms = try a.alloc(f64, m * n * nb);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_nb) |kb| {
                        var dot: i32 = 0;
                        for (0..128) |j| {
                            const kk = kb * 128 + j;
                            const lo: u8 = (codes[col * row_b + kk / 2] >> @intCast((kk & 1) * 4)) & 0xF;
                            const hi: u8 = (codes[col * row_b + lo_b + kk / 4] >> @intCast((kk & 3) * 2)) & 0x3;
                            const w: i32 = if (use_lut) lut[lo | (hi << 4)] else (@as(i32, lo | (hi << 4)) - 32) * 4;
                            dot += @as(i32, act[r * k + kk]) * w;
                        }
                        const ws = ref.f16ToF32(std.mem.readInt(u16, sp[hdr + (col * nb + kb) * 2 ..][0..2], .little));
                        const t = (@as(f32, @floatFromInt(dot)) * asc[r * nb + kb]) * ws;
                        self.terms[(r * n + col) * nb + kb] = @floatCast(t);
                        acc += t;
                    }
                    if (eff_nb < nb) for (eff_nb..nb) |kb| {
                        self.terms[(r * n + col) * nb + kb] = 0;
                    };
                    self.want_f32[r * n + col] = acc;
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(sp);
                self.out0 = try self.rig.output(m * n * 4);
                return true;
            }
            const code_b = k / 2;
            const sub_b = k / 32;
            const codes = try a.alloc(u8, n * code_b);
            defer a.free(codes);
            const hsc = try a.alloc(u8, n * 2 + n * sub_b);
            defer a.free(hsc);
            if (fill == .stress) {
                @memset(codes, 0xFF);
                @memset(hsc[n * 2 ..], 0x00);
            } else {
                for (codes) |*v| v.* = rnd.int(u8);
                for (hsc[n * 2 ..]) |*v| v.* = rnd.int(u8);
            }
            for (0..n) |col| std.mem.writeInt(u16, hsc[col * 2 ..][0..2], ref.f32ToF16(if (fill == .stress) 1.0 else 0.125), .little);
            for (0..m) |r| {
                if (!is_blk) {
                    asc[r] = 0.25;
                    for (0..k) |kk| act[r * k + kk] = rnd.intRangeAtMost(i8, -16, 16);
                } else for (0..nb) |kb| {
                    const av: i8 = if (fill == .stress) (if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1) else 0;
                    for (0..128) |j| act[r * k + kb * 128 + j] = if (fill == .stress) av else rnd.intRangeAtMost(i8, -16, 16);
                    asc[r * nb + kb] = if (fill == .stress) (if (kb == 0 or kb + 1 == nb) 256.0 else 1.0) else 0.25;
                }
            }
            if (fill == .nonfinite and m >= 3) {
                const stride = if (is_blk) nb else 1;
                asc[0] = std.math.nan(f32);
                asc[stride] = std.math.inf(f32);
                asc[2 * stride] = -std.math.inf(f32);
            }
            self.want_f32 = try a.alloc(f32, m * n);
            self.terms = try a.alloc(f64, m * n * nb);
            const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
            for (0..m) |r| for (0..n) |col| {
                const ws = ref.f16ToF32(std.mem.readInt(u16, hsc[col * 2 ..][0..2], .little));
                var facc: f32 = 0.0;
                var iacc: i32 = 0;
                for (0..eff_nb) |kb| {
                    const dot = ref.hsq4Dot(act, codes, hsc[n * 2 ..], r, col, k, kb);
                    if (is_blk) {
                        const t = @as(f32, @floatFromInt(dot)) * asc[r * nb + kb];
                        self.terms[(r * n + col) * nb + kb] = @floatCast(t);
                        facc += t;
                    } else {
                        iacc += dot;
                        self.terms[(r * n + col) * nb + kb] = @floatFromInt(dot);
                    }
                }
                if (eff_nb < nb) for (eff_nb..nb) |kb| {
                    self.terms[(r * n + col) * nb + kb] = 0;
                };
                self.want_f32[r * n + col] = if (is_blk) facc * ws else (@as(f32, @floatFromInt(iacc)) * asc[r]) * ws;
            };
            self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
            self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
            self.in2 = try self.rig.input(codes);
            self.in3 = try self.rig.input(hsc);
            self.out0 = try self.rig.output(m * n * 4);
            return true;
        }
        const num_experts: usize = 2;
        const is_gu = self.isGu();
        const rpe: usize = if (is_gu) 2 * n else n;
        const cs = k / 2;
        const ss = k / 32;
        const act = try a.alloc(i8, m * k);
        defer a.free(act);
        const asc = try a.alloc(f32, m);
        defer a.free(asc);
        const codes = try a.alloc(u8, num_experts * rpe * cs);
        defer a.free(codes);
        const total_rows = num_experts * rpe;
        const hsc = try a.alloc(u8, total_rows * 2 + total_rows * ss);
        defer a.free(hsc);
        for (act) |*v| v.* = rnd.intRangeAtMost(i8, -12, 12);
        for (asc) |*v| v.* = 0.25;
        for (codes) |*v| v.* = rnd.int(u8);
        for (0..total_rows) |i| std.mem.writeInt(u16, hsc[i * 2 ..][0..2], ref.f32ToF16(0.125), .little);
        for (hsc[total_rows * 2 ..]) |*v| v.* = rnd.int(u8);
        if (fill == .nonfinite and m >= 6) {
            asc[0] = std.math.nan(f32);
            asc[1] = std.math.inf(f32);
            asc[2] = -std.math.inf(f32);
        }
        var items_list: std.ArrayList(i32) = .empty;
        defer items_list.deinit(a);
        const members = try a.alloc(i32, m);
        defer a.free(members);
        for (0..m) |r| members[r] = @intCast(r);
        if (m >= 6) {
            const eids = [_]i32{ 0, 1, 0, -1, @intCast(num_experts), 1 };
            for (0..m) |r| {
                const eid: i32 = if (r < eids.len) eids[r] else @intCast(r % num_experts);
                try items_list.appendSlice(a, &.{ eid, @intCast(r), 1 });
            }
        } else {
            try items_list.appendSlice(a, &.{ 0, 0, @intCast(m) });
        }
        self.num_items = @intCast(items_list.items.len / 3);
        self.want_f32 = try a.alloc(f32, m * n);
        const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
        for (0..self.num_items) |it| {
            const eid = items_list.items[it * 3];
            const first: usize = @intCast(items_list.items[it * 3 + 1]);
            const nrows: usize = @intCast(items_list.items[it * 3 + 2]);
            for (0..nrows) |ri| {
                const r: usize = @intCast(members[first + ri]);
                if (eid < 0 or @as(usize, @intCast(eid)) >= num_experts) {
                    @memset(self.want_f32[r * n ..][0..n], 0.0);
                    continue;
                }
                const eu: usize = @intCast(eid);
                const e_c = codes[eu * rpe * cs ..];
                const e_s = hsc[total_rows * 2 + eu * rpe * ss ..];
                const e_sup = hsc[eu * rpe * 2 ..];
                for (0..n) |col| {
                    var gd: i32 = 0;
                    for (0..eff_nb) |kb| gd += ref.hsq4Dot(act, e_c, e_s, r, col, k, kb);
                    const g_ws = ref.f16ToF32(std.mem.readInt(u16, e_sup[col * 2 ..][0..2], .little));
                    const gv = (@as(f32, @floatFromInt(gd)) * asc[r]) * g_ws;
                    if (is_gu) {
                        var ud: i32 = 0;
                        for (0..eff_nb) |kb| ud += ref.hsq4Dot(act, e_c, e_s, r, n + col, k, kb);
                        const u_ws = ref.f16ToF32(std.mem.readInt(u16, e_sup[(n + col) * 2 ..][0..2], .little));
                        const uv = (@as(f32, @floatFromInt(ud)) * asc[r]) * u_ws;
                        self.want_f32[r * n + col] = ref.siluF32(gv) * uv;
                    } else {
                        self.want_f32[r * n + col] = gv;
                    }
                }
            }
        }
        self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
        self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
        self.in2 = try self.rig.input(codes);
        self.in3 = try self.rig.input(hsc);
        self.in4 = try self.rig.input(std.mem.sliceAsBytes(items_list.items));
        self.in5 = try self.rig.input(std.mem.sliceAsBytes(members));
        self.out0 = try self.rig.output(m * n * 4);
        return true;
    }

    pub fn run(self: *Case) !void {
        const m: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        var args: hip.launch.Args = .{};
        if (!self.isMoE()) {
            try args.add(self.in0);
            try args.add(self.in1);
            try args.add(self.in2);
            try args.add(self.in3);
            try args.add(self.out0);
            try args.add(m);
            try args.add(n);
            try args.add(k);
            const f = switch (self.entry.kind) {
                .hi6_pre => self.fns.hi6_pre,
                .unif_pre => self.fns.unif_pre,
                .hsq4_pre => self.fns.hsq4_pre,
                else => self.fns.hsq4_pre_blk,
            };
            const gx: u32 = ((m + 127) / 128) * ((n + 127) / 128);
            try hip.launch.launch(f, .{ .grid = .{ .x = gx }, .block = .{ .x = 256 } }, self.rig.s, &args);
        } else {
            try args.add(self.in0);
            try args.add(self.in1);
            try args.add(self.in2);
            try args.add(self.in3);
            try args.add(self.in4);
            try args.add(self.in5);
            try args.add(self.out0);
            try args.add(@as(u32, 2));
            if (self.isGu()) try args.add(@as(u32, 1));
            try args.add(n);
            try args.add(k);
            const f = switch (self.entry.kind) {
                .moe_gu => self.fns.moe_gu,
                .moe_down => self.fns.moe_down,
                .moe_gu_wmma => self.fns.moe_gu_wmma,
                else => self.fns.moe_down_wmma,
            };
            const is_wmma = self.entry.kind == .moe_gu_wmma or self.entry.kind == .moe_down_wmma;
            const n_tile: u32 = if (self.entry.kind == .moe_down_wmma) 128 else if (self.entry.kind == .moe_gu_wmma) 64 else 4;
            try hip.launch.launch(f, .{
                .grid = .{ .x = (n + n_tile - 1) / n_tile, .y = self.num_items },
                .block = .{ .x = if (is_wmma) 256 else 128 },
            }, self.rig.s, &args);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const nb = self.shape.k / 128;
        for (want, mag, self.want_f32, 0..) |*w, *mg, v, i| {
            w.* = @floatCast(v);
            if (self.isBlkPre()) {
                var sum_mag: f64 = 0;
                for (self.terms[i * nb ..][0..nb]) |t| sum_mag += @abs(t);
                mg.* = sum_mag;
            } else mg.* = @abs(w.*);
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const nb = self.shape.k / 128;
        for (out, 0..) |*o, i| o.* = ref.sumOrder(self.terms[i * nb ..][0..nb], acc, order);
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        var nf: usize = 0;
        var fin: usize = 0;
        const got = std.mem.bytesAsSlice(f32, try self.rig.bytes(self.out0, self.want_f32.len * 4));
        const is_gu = self.isGu();
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(y)) nf += 1 else fin += 1;
            const ok = if (is_gu) ref.matchF32Ulps(x, y, 2) else ref.matchF32(x, y);
            if (!ok) return "hip sioq prefill/moe f32 mismatch";
        }
        if (gate == .nonfinite and (nf == 0 or fin == 0)) return "hip sioq prefill/moe nonfinite proof missing";
        return null;
    }
};

pub fn run(a: std.mem.Allocator, r: *hip.Runtime, s: hip.Stream, mod: *hip.Module) anyerror!g.Tally {
    const fns: Fns = .{
        .hi6_pre = try mod.function("tf_hip_sioq_hi6_lut64_prefill"),
        .unif_pre = try mod.function("tf_hip_sioq_hi6_unif_prefill"),
        .hsq4_pre = try mod.function("tf_hip_sioq_hsq4_g16_prefill"),
        .hsq4_pre_blk = try mod.function("tf_hip_sioq_hsq4_g16_prefill_blk128"),
        .moe_gu = try mod.function("tf_hip_sioq_hsq4_g16_moe_gu_silu"),
        .moe_down = try mod.function("tf_hip_sioq_hsq4_g16_moe_down"),
        .moe_gu_wmma = try mod.function("tf_hip_sioq_hsq4_g16_moe_gu_silu_wmma"),
        .moe_down_wmma = try mod.function("tf_hip_sioq_hsq4_g16_moe_down_wmma"),
    };
    var cases: [entries.len]Case = undefined;
    var list: [entries.len]g.Kernel = undefined;
    for (entries, &cases, &list) |e, *cs, *k| {
        cs.* = .{ .rig = .{ .a = a, .r = r, .s = s }, .fns = fns, .entry = e };
        k.* = cs.kernel();
    }
    defer for (&cases) |*cs| cs.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, &list, 0x510A, &t);
    return t;
}
