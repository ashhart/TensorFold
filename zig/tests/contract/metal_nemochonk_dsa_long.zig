//! Adversarial score-byte replacement and dynamic ix_heads NAX contracts for NemoChonk DSA on Metal.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("nemochonk_metal");
const rig_ = @import("rig.zig");
const topk_mod = @import("metal_nemochonk_dsa_topk.zig");

const c = contract.spec;
const g = contract.gates;
const rows_ = contract.rows;

const ix_dim: usize = 128;

const DsaRow = extern struct { slot: u32, pos: u32 };
const DsaArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32 = 2048,
    use_sparse: u32 = 1,
    splits: u32 = 1,
    qkv_stride: u32 = 4736,
    has_ix: u32 = 1,
    row_base: u32 = 0,
    scores_stride: u32 = 0,
    n_heads: u32 = 16,
    ix_heads: u32 = 4,
    ix_w_scale: f32 = 0.04419417382415922,
};

fn nextRng(st: *u64) u64 {
    st.* = st.* *% 6364136223846793005 +% 1442695040888963407;
    return st.*;
}

/// Adversarial BF16 covering wide exponents (2^-8..2^8), full 7-bit mantissas, and both signs.
fn advBf16(st: *u64) u16 {
    const r = nextRng(st) >> 32;
    const sign: u16 = @intCast((r & 1) << 15);
    const exp: u16 = @intCast((119 + ((r >> 1) % 17)) << 7);
    const mant: u16 = @intCast((r >> 8) & 0x7F);
    return sign | exp | mant;
}

fn replaceOnce(a: std.mem.Allocator, text: []const u8, sym: []const u8, old: []const u8, new: []const u8) ![]u8 {
    const from = std.mem.indexOf(u8, text, sym) orelse return error.ControlNotPlanted;
    const to = std.mem.indexOfPos(u8, text, from, "\n}\n") orelse return error.ControlNotPlanted;
    if (std.mem.count(u8, text[from..to], old) != 1) return error.ControlNotPlanted;
    const at = std.mem.indexOfPos(u8, text, from, old).?;
    return std.mem.concat(a, u8, &.{ text[0..at], new, text[at + old.len ..] });
}

fn scoreDepth(s: c.Shape) usize {
    return 4 + 31 + s.k / ix_dim;
}

fn wScale(ih: usize) f32 {
    return 1.0 / @sqrt(@as(f32, @floatFromInt(ix_dim * ih)));
}

pub const ScoreKind = enum { m1, m4, m8, nax };
pub const ScoreCtl = enum { none, nan_drop, drop_last, fp16_sums, write_past, hardcode_4 };

const ScoreProbe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    kind: ScoreKind,
    ctl: ScoreCtl,
    pipe: mtl.Pipeline,
    base_pipe: ?mtl.Pipeline,
    shape: c.Shape = .{ .rows = 1, .n = 1, .k = 512 },
    fill: g.Fill = .random,
    ih: usize = 4,
    keys: usize = 1,
    slots: usize = 1,
    q: []f32 = &.{},
    w: []f32 = &.{},
    k: []f32 = &.{},
    mrows_host: []DsaRow = &.{},
    q_ref: rig_.Ref = undefined,
    w_ref: rig_.Ref = undefined,
    k_ref: rig_.Ref = undefined,
    m_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,
    ref_out_ref: rig_.Ref = undefined,

    fn label(kind: ScoreKind, ctl: ScoreCtl) []const u8 {
        return switch (kind) {
            .m1 => "metal nemochonk dsa long scores_m1 nc_dsa_ix_scores_m1",
            .m4 => "metal nemochonk dsa long scores_m4 nc_dsa_ix_scores_m4",
            .m8 => switch (ctl) {
                .none => "metal nemochonk dsa long scores_m8 nc_dsa_ix_scores_m8",
                .nan_drop => "metal nemochonk dsa long scores_m8 control: w_ix NaN dropped",
                .drop_last => "metal nemochonk dsa long scores_m8 control: drops last key",
                .fp16_sums => "metal nemochonk dsa long scores_m8 control: dots in fp16",
                .write_past => "metal nemochonk dsa long scores_m8 control: writes past output",
                .hardcode_4 => unreachable,
            },
            .nax => switch (ctl) {
                .none => "metal nemochonk dsa nax scores nc_dsa_ix_scores_nax",
                .hardcode_4 => "metal nemochonk dsa nax scores control: hardcoded 4 heads",
                else => unreachable,
            },
        };
    }

    fn ctlGate(ctl: ScoreCtl) ?g.Gate {
        return switch (ctl) {
            .none => null,
            .nan_drop => .nonfinite,
            .drop_last, .hardcode_4 => .shapes,
            .fp16_sums => .sums,
            .write_past => .repeat,
        };
    }

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: ScoreKind, ctl: ScoreCtl) !ScoreProbe {
        const base_src = if (kind == .nax) sources.dsa_nax else sources.dsa_long;
        const text = switch (ctl) {
            .none => try a.dupe(u8, base_src),
            .nan_drop => try replaceOnce(
                a,
                base_src,
                "void nc_dsa_ix_scores_exact_impl(",
                "sm_w[tid][h] = float(wr[h]) * a.ix_w_scale;",
                "{ const float wv = float(wr[h]) * a.ix_w_scale; sm_w[tid][h] = isnan(wv) ? 0.0f : wv; }",
            ),
            .drop_last => try replaceOnce(
                a,
                base_src,
                "void nc_dsa_ix_scores_exact_impl(",
                "if (uint(ri) < q_rem && j < sm_cend[ri]) {",
                "if (uint(ri) < q_rem && j + 1u < sm_cend[ri]) {",
            ),
            .fp16_sums => blk: {
                const s1 = try replaceOnce(
                    a,
                    base_src,
                    "void nc_dsa_ix_scores_exact_impl(",
                    "const float d0 = simd_sum(qv.x * k0.x + qv.y * k0.y + qv.z * k0.z + qv.w * k0.w);",
                    "const float d0 = simd_sum(float(half(qv.x) * half(k0.x) + half(qv.y) * half(k0.y) + half(qv.z) * half(k0.z) + half(qv.w) * half(k0.w)));",
                );
                defer a.free(s1);
                break :blk try replaceOnce(
                    a,
                    s1,
                    "void nc_dsa_ix_scores_exact_impl(",
                    "const float d = simd_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);",
                    "const float d = simd_sum(float(half(qv.x) * half(kv.x) + half(qv.y) * half(kv.y) + half(qv.z) * half(kv.z) + half(qv.w) * half(kv.w)));",
                );
            },
            .write_past => try replaceOnce(
                a,
                base_src,
                "void nc_dsa_ix_scores_exact_impl(",
                "dst[3] = t3[ri];",
                "dst[3] = t3[ri]; if (tg.x == 0u && tg.y == 0u && sg == 0u && ri == 0) scores[ulong(a.rows) * stride] = 0.0f;",
            ),
            .hardcode_4 => try replaceOnce(
                a,
                base_src,
                "void nc_dsa_ix_scores_nax(",
                "for (uint h = 0u; h < ih; ++h) {",
                "for (uint h = 0u; h < 4u; ++h) {",
            ),
        };
        defer a.free(text);
        const sym = switch (kind) {
            .m1 => "nc_dsa_ix_scores_m1",
            .m4 => "nc_dsa_ix_scores_m4",
            .m8 => "nc_dsa_ix_scores_m8",
            .nax => "nc_dsa_ix_scores_nax",
        };
        var opts = mtl.CompileOptions.mlx();
        if (kind == .nax) opts.language = mtl.types.languageVersion(4, 0);
        const pipe = try rig_.pipelineWith(device, text, sym, opts);
        errdefer pipe.deinit();
        const base_pipe = if (kind == .nax) null else try rig_.pipeline(device, sources.dsa, "nc_dsa_ix_scores");
        return .{
            .a = a,
            .arena = .init(a),
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .ctl = ctl,
            .pipe = pipe,
            .base_pipe = base_pipe,
        };
    }

    fn deinit(self: *ScoreProbe) void {
        self.pipe.deinit();
        if (self.base_pipe) |p| p.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = g.hooks(ScoreProbe);

    fn served(kind: ScoreKind) []const c.Shape {
        return switch (kind) {
            .m1 => comptime &.{
                .{ .rows = 5, .n = 257, .k = 512 },
                .{ .rows = 1, .n = 1, .k = 512 },
                .{ .rows = 1, .n = 3, .k = 512 },
                .{ .rows = 1, .n = 4, .k = 512 },
                .{ .rows = 1, .n = 255, .k = 512 },
                .{ .rows = 1, .n = 256, .k = 512 },
                .{ .rows = 1, .n = 2049, .k = 512 },
                .{ .rows = 4, .n = 513, .k = 1024 },
            },
            .m4 => comptime &.{
                .{ .rows = 4, .n = 257, .k = 512 },
                .{ .rows = 2, .n = 3, .k = 512 },
                .{ .rows = 3, .n = 255, .k = 512 },
                .{ .rows = 4, .n = 256, .k = 512 },
                .{ .rows = 4, .n = 2049, .k = 1024 },
            },
            .m8 => comptime &.{
                .{ .rows = 8, .n = 257, .k = 512 },
                .{ .rows = 5, .n = 3, .k = 512 },
                .{ .rows = 7, .n = 255, .k = 512 },
                .{ .rows = 8, .n = 256, .k = 512 },
                .{ .rows = 9, .n = 257, .k = 512 },
                .{ .rows = 16, .n = 513, .k = 1024 },
                .{ .rows = 16, .n = 2049, .k = 1024 },
            },
            .nax => comptime &.{
                .{ .rows = 8, .n = 2112, .k = 1024 },
                .{ .rows = 16, .n = 2049, .k = 512 },
                .{ .rows = 16, .n = 2049, .k = 1024 },
                .{ .rows = 64, .n = 2112, .k = 512 },
                .{ .rows = 70, .n = 2112, .k = 1024 },
            },
        };
    }

    fn kernel(self: *ScoreProbe) g.Kernel {
        const is_rep = self.kind != .nax;
        return .{ .ctx = self, .vt = &vt, .control = ctlGate(self.ctl), .spec = .{
            .name = label(self.kind, self.ctl),
            .accum = .f32,
            .depth = scoreDepth,
            .ops = 8,
            .out = .f32,
            .replaces = if (is_rep) "nc_dsa_ix_scores" else null,
            .nan = .{ .stated = if (is_rep) "bit-equal to nc_dsa_ix_scores on NaN, +Inf, -Inf and 0*Inf" else "relu drops NaN dots; fma propagates Inf and NaN weights" },
            .served = served(self.kind),
        } };
    }

    pub fn count(self: *ScoreProbe) usize {
        return self.shape.rows * self.keys;
    }

    pub fn prepare(self: *ScoreProbe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or (shape.k != 512 and shape.k != 1024)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.fill = fill;
        self.ih = shape.k / ix_dim;
        self.keys = shape.n;
        self.slots = if (self.kind == .m1 and shape.rows > 1) @min(shape.rows, 3) else 1;
        const a = self.arena.allocator();
        const q_bits = try a.alloc(u16, shape.rows * self.ih * ix_dim);
        const w_bits = try a.alloc(u16, shape.rows * self.ih);
        const k_bits = try a.alloc(u16, self.slots * self.keys * ix_dim);
        var st = seed ^ 0x51A7_900D_1234_5678;
        if (fill == .stress) {
            @memset(w_bits, c.toBf16(1.0));
            for (q_bits, 0..) |*dst, idx| {
                const d = idx % ix_dim;
                dst.* = c.toBf16(if (d == 0 or d == 127) 128.0 else 1.0);
            }
            for (k_bits, 0..) |*dst, idx| {
                const d = idx % ix_dim;
                dst.* = c.toBf16(if (d == 0) 128.0 else if (d == 127) -128.0 else if (d == 1) 0.0625 else 0.0);
            }
        } else {
            for (q_bits) |*dst| dst.* = advBf16(&st);
            for (w_bits) |*dst| dst.* = c.toBf16(0.5 + @as(f32, @floatFromInt(nextRng(&st) % 17)) / 16.0);
            for (k_bits) |*dst| dst.* = advBf16(&st);
        }
        if (fill == .nonfinite) {
            const qnan = c.toBf16(std.math.nan(f32));
            const pinf = c.toBf16(std.math.inf(f32));
            const ninf = c.toBf16(-std.math.inf(f32));
            q_bits[0] = qnan;
            if (shape.rows > 1) w_bits[self.ih] = qnan;
            if (shape.rows > 2) {
                for (0..ix_dim) |d| q_bits[(2 * self.ih) * ix_dim + d] = c.toBf16(1.0);
                k_bits[0] = pinf;
            }
            if (shape.rows > 3) {
                for (0..ix_dim) |d| q_bits[(3 * self.ih) * ix_dim + d] = c.toBf16(1.0);
                w_bits[3 * self.ih] = c.toBf16(0.0);
            }
            if (shape.rows > 4 and self.keys > 1) k_bits[ix_dim] = ninf;
            if (shape.rows > 1 and self.keys > 2) {
                for (0..ix_dim) |d| {
                    q_bits[(1 * self.ih) * ix_dim + d] = c.toBf16(1.0);
                    k_bits[2 * ix_dim + d] = c.toBf16(1.0);
                }
            }
        }
        self.q = try a.alloc(f32, q_bits.len);
        self.w = try a.alloc(f32, w_bits.len);
        self.k = try a.alloc(f32, k_bits.len);
        for (self.q, q_bits) |*dst, b| dst.* = c.fromBf16(b);
        for (self.w, w_bits) |*dst, b| dst.* = c.fromBf16(b);
        for (self.k, k_bits) |*dst, b| dst.* = c.fromBf16(b);

        self.mrows_host = try a.alloc(DsaRow, shape.rows);
        for (self.mrows_host, 0..) |*mr, r| {
            const pos: u32 = if (self.kind == .nax or fill != .random or self.keys <= 8)
                @intCast(self.keys - 1)
            else
                @intCast(self.keys - 1 - @min(r, 3));
            mr.* = .{ .slot = @intCast(r % self.slots), .pos = pos };
        }
        self.q_ref = try self.rig.input(std.mem.sliceAsBytes(q_bits));
        self.w_ref = try self.rig.input(std.mem.sliceAsBytes(w_bits));
        self.k_ref = try self.rig.input(std.mem.sliceAsBytes(k_bits));
        self.m_ref = try self.rig.input(std.mem.sliceAsBytes(self.mrows_host));
        self.out_ref = try self.rig.output(self.count() * 4);
        @memset(self.rig.bytes(self.out_ref, self.count() * 4), 0);
        if (self.base_pipe != null) {
            self.ref_out_ref = try self.rig.scratch(self.count() * 4);
            @memset(self.rig.bytes(self.ref_out_ref, self.count() * 4), 0);
        }
        return true;
    }

    fn args(self: *const ScoreProbe) DsaArgs {
        return .{
            .rows = @intCast(self.shape.rows),
            .slot_keys = @intCast(self.keys),
            .topk = if (self.kind == .nax) 2048 else 0,
            .scores_stride = @intCast(self.keys),
            .ix_heads = @intCast(self.ih),
            .ix_w_scale = wScale(self.ih),
        };
    }

    pub fn run(self: *ScoreProbe) !void {
        @memset(self.rig.bytes(self.out_ref, self.count() * 4), 0);
        const da = self.args();
        const pass = self.rig.begin();
        pass.e.setPipeline(self.pipe);
        pass.e.setBuffer(self.q_ref.buf, self.q_ref.off, 0);
        pass.e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
        pass.e.setBuffer(self.k_ref.buf, self.k_ref.off, 2);
        pass.e.setBuffer(self.m_ref.buf, self.m_ref.off, 3);
        pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 4);
        pass.e.setValue(da, 5);
        const grid = switch (self.kind) {
            .m1 => mtl.Size.of((da.slot_keys + 255) / 256, da.rows, 1),
            .m4 => mtl.Size.of((da.slot_keys + 255) / 256, (da.rows + 3) / 4, 1),
            .m8 => mtl.Size.of((da.slot_keys + 255) / 256, (da.rows + 7) / 8, 1),
            .nax => mtl.Size.of((da.slot_keys + 63) / 64, (da.rows + 63) / 64, 1),
        };
        const tg: usize = if (self.kind == .m1) 256 else 128;
        pass.e.dispatchGroups(grid, mtl.Size.of(tg, 1, 1));
        try self.rig.finish(pass);
    }

    pub fn replaced(self: *ScoreProbe) ![]const u8 {
        const bp = self.base_pipe orelse return error.MissingBaseline;
        @memset(self.rig.bytes(self.ref_out_ref, self.count() * 4), 0);
        const da = self.args();
        const pass = self.rig.begin();
        pass.e.setPipeline(bp);
        pass.e.setBuffer(self.q_ref.buf, self.q_ref.off, 0);
        pass.e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
        pass.e.setBuffer(self.k_ref.buf, self.k_ref.off, 2);
        pass.e.setBuffer(self.m_ref.buf, self.m_ref.off, 3);
        pass.e.setBuffer(self.ref_out_ref.buf, self.ref_out_ref.off, 4);
        pass.e.setValue(da, 5);
        pass.e.dispatchGroups(mtl.Size.of((da.slot_keys + 31) / 32, da.rows, 1), mtl.Size.of(128, 1, 1));
        try self.rig.finish(pass);
        return self.rig.bytes(self.ref_out_ref, self.count() * 4);
    }

    pub fn check(self: *ScoreProbe, at: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (at == .shapes and self.base_pipe == null) {
            const n = self.count();
            const want = try self.a.alloc(f64, n);
            defer self.a.free(want);
            const mag = try self.a.alloc(f64, n);
            defer self.a.free(mag);
            try self.reference(want, mag);
            const sp = self.kernel().spec;
            for (want, mag, 0..) |w, m, i| {
                const limit = c.bound(sp, self.shape, w, m);
                const gv = c.read(.f32, got, i);
                if (gv != w and !(@abs(gv - w) <= limit)) return "output exceeds fp64 bound";
            }
            return null;
        }
        if (at != .nonfinite) return null;
        if (self.base_pipe != null) {
            const want = try self.replaced();
            if (!std.mem.eql(u8, got, want)) return "non-finite bytes differ from nc_dsa_ix_scores";
            var nf: usize = 0;
            for (0..self.count()) |i| if (c.classOf(c.read(.f32, got, i)) != .finite) {
                nf += 1;
            };
            if (nf == 0 or nf == self.count()) return "planted non-finite values produced vacuous classes";
            return null;
        }
        const want = try self.a.alloc(f64, self.count());
        defer self.a.free(want);
        const mag = try self.a.alloc(f64, self.count());
        defer self.a.free(mag);
        try self.reference(want, mag);
        var nf: usize = 0;
        for (want, 0..) |w, i| {
            if (c.classOf(w) != .finite) nf += 1;
            if (c.classOf(c.read(.f32, got, i)) != c.classOf(w)) return "non-finite output class mismatch vs relu-fp64";
        }
        if (nf == 0 or nf == self.count()) return "planted non-finite values produced vacuous classes";
        return null;
    }

    fn eval(self: *const ScoreProbe, acc: c.Accum, order: g.Order, out: []f64, mag: ?[]f64) void {
        const ws: f64 = wScale(self.ih);
        var terms: [ix_dim]f64 = undefined;
        @memset(out, 0);
        if (mag) |m| @memset(m, 0);
        for (0..self.shape.rows) |r| {
            const mr = self.mrows_host[r];
            const c_end: usize = mr.pos + 1;
            const slot_off = @as(usize, mr.slot) * self.keys;
            for (0..c_end) |j| {
                var total: f64 = 0;
                var total_mag: f64 = 0;
                for (0..self.ih) |h| {
                    const qb = self.q[(r * self.ih + h) * ix_dim ..][0..ix_dim];
                    const kb = self.k[(slot_off + j) * ix_dim ..][0..ix_dim];
                    var dot_mag: f64 = 0;
                    for (&terms, qb, kb) |*t, qv, kv| {
                        t.* = @as(f64, qv) * @as(f64, kv);
                        dot_mag += @abs(t.*);
                    }
                    const d = rows_.sumIn(acc, order, &terms);
                    const wh = @as(f64, self.w[r * self.ih + h]) * ws;
                    if (d > 0) {
                        total += wh * d;
                        total_mag += @abs(wh) * dot_mag;
                    }
                }
                out[r * self.keys + j] = total;
                if (mag) |m| m[r * self.keys + j] = total_mag;
            }
        }
    }

    pub fn reference(self: *ScoreProbe, want: []f64, mag: []f64) !void {
        self.eval(.none, .sequential, want, mag);
    }

    pub fn simulate(self: *ScoreProbe, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.eval(acc, order, out, null);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    scores: std.ArrayList(*ScoreProbe) = .empty,
    topks: std.ArrayList(*topk_mod.TopkProbe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.destroy();
        try s.addScore(.m1, .none, only);
        try s.addScore(.m4, .none, only);
        for ([_]ScoreCtl{ .none, .nan_drop, .drop_last, .fp16_sums, .write_past }) |ctl| try s.addScore(.m8, ctl, only);
        for (std.enums.values(topk_mod.TopkCtl)) |ctl| try s.addTopk(ctl, only);
        if (device.tensorUnits()) {
            try s.addScore(.nax, .none, only);
            try s.addScore(.nax, .hardcode_4, only);
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.scores.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.scores.deinit(s.a);
        for (s.topks.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.topks.deinit(s.a);
        s.a.destroy(s);
    }

    fn addScore(s: *Suite, kind: ScoreKind, ctl: ScoreCtl, only: ?[]const u8) !void {
        const name = ScoreProbe.label(kind, ctl);
        if (only) |text| if (std.mem.indexOf(u8, name, text) == null) return;
        const p = try s.a.create(ScoreProbe);
        errdefer s.a.destroy(p);
        p.* = try ScoreProbe.init(s.a, s.device, s.queue, kind, ctl);
        errdefer p.deinit();
        try contract.register(s.a, &s.scores, s.kernels, p, p.kernel());
    }

    fn addTopk(s: *Suite, ctl: topk_mod.TopkCtl, only: ?[]const u8) !void {
        const name = topk_mod.TopkProbe.label(ctl);
        if (only) |text| if (std.mem.indexOf(u8, name, text) == null) return;
        const p = try s.a.create(topk_mod.TopkProbe);
        errdefer s.a.destroy(p);
        p.* = try topk_mod.TopkProbe.init(s.a, s.device, s.queue, ctl);
        errdefer p.deinit();
        try contract.register(s.a, &s.topks, s.kernels, p, p.kernel());
    }
};
