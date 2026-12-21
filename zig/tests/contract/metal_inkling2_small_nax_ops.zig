//! Contract suite for Inkling 2 Small Metal 4 NAX fused conv, partial-widen, DSpark kappa, Q4 GEMM, and GQA2.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const bf = contract.bf16_round.bf16;
const rig_ = @import("rig.zig");
const controls = @import("metal_inkling2_small_nax_controls.zig");
const exl3_src = @import("inkling2_exl3_metal");
const tf = @import("tensorfold");
const ink_host = tf.inkling2_metal_host;

const H: usize = 4608;
const RNN_W: usize = 768;
const RNN_COLS: usize = 9728;
const HEADS: usize = 48;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const D_REL: usize = 16;
const EXTENT: usize = 1024;

const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
const KappaArgs = extern struct { rows: u32, stride_s: u32, row_off: u32, streams: u32 };
const ConvArgs = extern struct { rows: u32, channels: u32 };
const MlpPWArgs = extern struct { count: u32 };
const SegArgs = extern struct { row0: i32, n: i32, p0: i32, pad: i32 = 0, off: i64 };
const AttnArgs = extern struct { heads: u32, kv_heads: u32, ring: u32, window: u32, chunk: u32, c0: u32, chunks: u32, scale: f32 };

pub const Kind = enum {
    conv_static_fused,
    mlp_partial_widen,
    dspark_kappa,
    q4_gemm_8,
    q4_gemm_16,
    attn_gqa2,
};

fn depthOf(s: c.Shape) usize {
    return s.k + 64;
}

fn roundSlice(vals: []f32) void {
    for (vals) |*v| v.* = c.fromBf16(c.toBf16(v.*));
}

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    kind: Kind,
    ctl: ?controls.F32Control,
    pipe: mtl.Pipeline,
    shape: c.Shape = undefined,
    served: [3]c.Shape = undefined,
    served_len: usize = 0,
    f: [5][]f32 = @splat(&.{}),
    u16s: []u16 = &.{},
    refs: [10]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    aux_out: rig_.Ref = undefined,

    fn setServed(self: *Probe, list: []const c.Shape) void {
        @memcpy(self.served[0..list.len], list);
        self.served_len = list.len;
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, ctl: ?controls.F32Control) !Probe {
        const suffix = if (ctl) |ct|
            try controls.f32Source(a, ink_host.small_f32_kernels.dense_f32_suffix, ct)
        else
            try a.dupe(u8, ink_host.small_f32_kernels.dense_f32_suffix);
        defer a.free(suffix);
        const text = try std.mem.concat(a, u8, &.{ exl3_src.dense_units, suffix });
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const sym: [:0]const u8 = switch (kind) {
            .conv_static_fused => "tf_ink2_small_conv_static_fused",
            .mlp_partial_widen => "tf_ink2_small_mlp_partial_widen",
            .dspark_kappa => "tf_ink2_small_dspark_kappa_fast",
            .q4_gemm_8 => "tf_ink2_small_q4_gemm_8",
            .q4_gemm_16 => "tf_ink2_small_q4_gemm_16",
            .attn_gqa2 => "tf_ink2_small_attn_gqa2",
        };
        const pipe = try mtl.Pipeline.init(device, lib, sym, false);
        var self: Probe = .{ .a = a, .arena = .init(a), .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .ctl = ctl, .pipe = pipe };
        switch (kind) {
            .conv_static_fused => self.setServed(&.{ .{ .rows = 1, .n = 128, .k = 4 }, .{ .rows = 5, .n = 512, .k = 4 }, .{ .rows = 17, .n = 300, .k = 4 } }),
            .mlp_partial_widen => self.setServed(&.{ .{ .rows = 1, .n = 512, .k = 1 }, .{ .rows = 3, .n = 1025, .k = 1 } }),
            .dspark_kappa => self.setServed(&.{ .{ .rows = 1, .n = RNN_W, .k = 1 }, .{ .rows = 5, .n = RNN_W, .k = 3 }, .{ .rows = 7, .n = RNN_W, .k = 2 } }),
            .q4_gemm_8 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 5, .n = 90, .k = 512 }, .{ .rows = 8, .n = 64, .k = 1024 } }),
            .q4_gemm_16 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 13, .n = 90, .k = 512 }, .{ .rows = 17, .n = 64, .k = 512 } }),
            .attn_gqa2 => self.setServed(&.{ .{ .rows = 1, .n = 24, .k = 0 }, .{ .rows = 4, .n = 40, .k = 16 } }),
        }
        return self;
    }

    pub fn deinit(self: *Probe) void {
        self.rig.deinit();
        self.arena.deinit();
        self.pipe.deinit();
    }

    const vt_checked = g.hooks(Probe);
    const vt_plain = blk: {
        var vt = g.hooks(Probe);
        vt.check = null;
        break :blk vt;
    };

    pub fn label(kind: Kind) []const u8 {
        return switch (kind) {
            .conv_static_fused => "metal inkling2 small_nax tf_ink2_small_conv_static_fused",
            .mlp_partial_widen => "metal inkling2 small_nax tf_ink2_small_mlp_partial_widen",
            .dspark_kappa => "metal inkling2 small_nax tf_ink2_small_dspark_kappa_fast",
            .q4_gemm_8 => "metal inkling2 small_nax tf_ink2_small_q4_gemm_8",
            .q4_gemm_16 => "metal inkling2 small_nax tf_ink2_small_q4_gemm_16",
            .attn_gqa2 => "metal inkling2 small_nax tf_ink2_small_attn_gqa2",
        };
    }

    pub fn kernel(self: *Probe) g.Kernel {
        const checked = self.kind == .conv_static_fused or self.kind == .mlp_partial_widen;
        const out_elem: c.Elem = if (self.kind == .dspark_kappa or self.kind == .attn_gqa2) .f32 else .bf16;
        return .{
            .ctx = self,
            .vt = if (checked) &vt_checked else &vt_plain,
            .control = if (self.ctl != null) .shapes else null,
            .spec = .{
                .name = if (self.ctl) |ct| controls.f32Name(ct) else label(self.kind),
                .accum = if (self.kind == .mlp_partial_widen) .none else .f32,
                .depth = depthOf,
                .ops = if (self.kind == .attn_gqa2) 96 else if (self.kind == .mlp_partial_widen) 2 else 16,
                .mids = if (self.kind == .attn_gqa2) 2 else 1,
                .out = out_elem,
                .served = self.served[0..self.served_len],
                .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "BF16/FP16 nodes or pointwise ops checked directly against FP64" },
            },
        };
    }

    pub fn count(self: *Probe) usize {
        return switch (self.kind) {
            .dspark_kappa => self.shape.rows * self.shape.k * RNN_W,
            .attn_gqa2 => self.shape.rows * HEADS * (HEAD_DIM + 2),
            else => self.shape.rows * self.shape.n,
        };
    }

    fn floats(self: *Probe, n: usize, rng: std.Random, scale: f32) ![]f32 {
        const out = try self.arena.allocator().alloc(f32, n);
        for (out) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
        return out;
    }

    fn inBuf(self: *Probe, vals: []const f32, as_bf: bool) !rig_.Ref {
        if (!as_bf) return self.rig.input(std.mem.sliceAsBytes(vals));
        const bits = try self.arena.allocator().alloc(u16, vals.len);
        for (bits, vals) |*b, v| b.* = c.toBf16(v);
        return self.rig.input(std.mem.sliceAsBytes(bits));
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 32) return false;
        if (self.kind == .dspark_kappa and shape.rows > 7) return false;
        if (self.kind == .attn_gqa2 and (shape.rows > 8 or shape.rows > shape.n)) return false;
        var ok = false;
        for (self.served[0..self.served_len]) |s| if (s.n == shape.n and s.k == shape.k) {
            ok = true;
            break;
        };
        if (!ok) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.f = @splat(&.{});
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const r = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const nf = fill == .nonfinite;
        switch (self.kind) {
            .conv_static_fused => {
                self.f[0] = try self.floats(3 * n, rng, 0.5);
                self.f[1] = try self.floats(r * n, rng, 0.5);
                self.f[2] = try self.floats(n * 4, rng, 0.5);
                for (self.f[0..3]) |vals| roundSlice(vals);
                if (nf) self.f[1][0] = std.math.nan(f32);
                for (0..3) |i| self.refs[i] = try self.inBuf(self.f[i], true);
                self.out = try self.rig.output(r * n * 2);
                self.aux_out = try self.rig.scratch((r + 3) * n * 2);
            },
            .mlp_partial_widen => {
                self.f[0] = try self.floats(r * n, rng, 1.0);
                self.f[1] = try self.floats(r * n, rng, 1.0);
                roundSlice(self.f[1]);
                if (nf) self.f[0][0] = std.math.nan(f32);
                self.refs[0] = try self.inBuf(self.f[1], true);
                self.aux_out = try self.rig.scratch(r * n * 4);
                self.out = try self.rig.output(r * n * 2);
            },
            .dspark_kappa => {
                const streams = k;
                self.f[0] = try self.floats(streams * r * H, rng, 0.25);
                self.f[1] = try self.floats(streams * H, rng, 0.25);
                self.f[2] = try self.floats(RNN_W * RNN_COLS, rng, 0.125);
                self.f[3] = try self.floats(RNN_W, rng, 0.25);
                for (self.f[0..4]) |vals| roundSlice(vals);
                if (nf) self.f[0][0] = std.math.nan(f32);
                self.refs[0] = try self.inBuf(self.f[0], true);
                for (0..8) |si| self.refs[1 + si] = try self.inBuf(self.f[1][(if (si < streams) si else 0) * H ..][0..H], true);
                self.refs[9] = try self.inBuf(self.f[2], true);
                self.aux_out = try self.inBuf(self.f[3], true);
                self.out = try self.rig.output(r * streams * RNN_W * 4);
            },
            .q4_gemm_8, .q4_gemm_16 => {
                const ng = k / 64;
                self.f[0] = try self.floats(r * k, rng, 0.5);
                self.f[1] = try self.floats(n * ng, rng, 0.125);
                self.f[2] = try self.floats(n * ng, rng, 0.25);
                for (self.f[0..3]) |vals| roundSlice(vals);
                if (nf) self.f[0][0] = std.math.nan(f32);
                const w_lin = try self.arena.allocator().alloc(u16, n * (k / 4));
                for (w_lin) |*u| u.* = rng.int(u16);
                self.u16s = w_lin;
                const w_pack = try self.arena.allocator().dupe(u16, w_lin);
                var gi: usize = 0;
                while (gi < w_pack.len) : (gi += 16) {
                    const src = w_pack[gi..][0..16].*;
                    for (0..4) |hx4| for (0..4) |sub| {
                        w_pack[gi + hx4 * 4 + sub] = src[sub * 4 + hx4];
                    };
                }
                self.refs[0] = try self.rig.input(std.mem.sliceAsBytes(w_pack));
                self.refs[1] = try self.inBuf(self.f[1], true);
                self.refs[2] = try self.inBuf(self.f[2], true);
                self.refs[3] = try self.inBuf(self.f[0], true);
                self.out = try self.rig.output(r * n * 2);
            },
            .attn_gqa2 => {
                const ring: usize = 64;
                self.f[0] = try self.floats(r * HEADS * HEAD_DIM, rng, 0.25);
                self.f[1] = try self.floats(KV_HEADS * ring * HEAD_DIM, rng, 0.25);
                self.f[2] = try self.floats(KV_HEADS * ring * HEAD_DIM, rng, 0.25);
                self.f[3] = try self.floats(r * HEADS * D_REL, rng, 0.25);
                self.f[4] = try self.floats(D_REL * EXTENT, rng, 0.125);
                for (self.f[0..5]) |vals| roundSlice(vals);
                if (nf) self.f[0][0] = std.math.nan(f32);
                const rpos = try self.arena.allocator().alloc(i32, r);
                const rseg = try self.arena.allocator().alloc(i32, r);
                for (0..r) |i| {
                    rpos[i] = @intCast(n - r + i);
                    rseg[i] = 0;
                }
                const seg = SegArgs{ .row0 = 0, .n = @intCast(r), .p0 = @intCast(n - r), .off = 0 };
                for (0..5) |i| self.refs[i] = try self.inBuf(self.f[i], true);
                self.refs[5] = try self.rig.input(std.mem.asBytes(&seg));
                self.refs[6] = try self.rig.input(std.mem.sliceAsBytes(rpos));
                self.refs[7] = try self.rig.input(std.mem.sliceAsBytes(rseg));
                self.out = try self.rig.output(r * HEADS * HEAD_DIM * 4);
                self.aux_out = try self.rig.output(r * HEADS * 8);
            },
        }
        return true;
    }

    pub fn run(self: *Probe) !void {
        if (self.kind == .mlp_partial_widen) {
            @memcpy(self.rig.bytes(self.aux_out, self.f[0].len * 4), std.mem.sliceAsBytes(self.f[0]));
        }
        const pass = self.rig.begin();
        const e = pass.e;
        const r: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        e.setPipeline(self.pipe);
        switch (self.kind) {
            .conv_static_fused => {
                for (0..3) |i| e.setBuffer(self.refs[i].buf, self.refs[i].off, i);
                e.setBuffer(self.out.buf, self.out.off, 3);
                e.setBuffer(self.aux_out.buf, self.aux_out.off, 4);
                e.setValue(ConvArgs{ .rows = r, .channels = n }, 5);
                e.dispatchGroups(mtl.Size.of((n + 255) / 256, (r + 15) / 16, 1), mtl.Size.of(256, 1, 1));
            },
            .mlp_partial_widen => {
                e.setBuffer(self.aux_out.buf, self.aux_out.off, 0);
                e.setBuffer(self.refs[0].buf, self.refs[0].off, 1);
                e.setBuffer(self.out.buf, self.out.off, 2);
                e.setValue(MlpPWArgs{ .count = r * n }, 3);
                e.dispatchThreads(mtl.Size.of(r * n, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .dspark_kappa => {
                for (0..10) |i| e.setBuffer(self.refs[i].buf, self.refs[i].off, i);
                e.setBuffer(self.aux_out.buf, self.aux_out.off, 10);
                e.setBuffer(self.out.buf, self.out.off, 11);
                e.setValue(KappaArgs{ .rows = r, .stride_s = r, .row_off = 0, .streams = k }, 12);
                e.dispatchGroups(mtl.Size.of(96, k, 1), mtl.Size.of(256, 1, 1));
            },
            .q4_gemm_8, .q4_gemm_16 => {
                for (0..4) |i| e.setBuffer(self.refs[i].buf, self.refs[i].off, i);
                e.setBuffer(self.out.buf, self.out.off, 4);
                e.setValue(DenseArgs{ .rows = r, .n = n, .k = k, .ldy = n }, 5);
                const br: u32 = if (self.kind == .q4_gemm_8) 8 else 16;
                e.dispatchGroups(mtl.Size.of((n + 31) / 32, (r + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
            },
            .attn_gqa2 => {
                for (0..6) |i| e.setBuffer(self.refs[i].buf, self.refs[i].off, i);
                e.setBuffer(self.out.buf, self.out.off, 6);
                e.setBuffer(self.aux_out.buf, self.aux_out.off, 7);
                e.setBuffer(self.refs[6].buf, self.refs[6].off, 8);
                e.setBuffer(self.refs[7].buf, self.refs[7].off, 9);
                const scale: f32 = 1.0 / @sqrt(@as(f32, HEAD_DIM));
                e.setValue(AttnArgs{ .heads = HEADS, .kv_heads = KV_HEADS, .ring = 64, .window = k, .chunk = 64, .c0 = 0, .chunks = 1, .scale = scale }, 10);
                e.dispatchGroups(mtl.Size.of(r * (HEADS / 2), 1, 1), mtl.Size.of(32, 1, 1));
            },
        }
        try self.rig.finish(pass);
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        const r = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        switch (self.kind) {
            .conv_static_fused => {
                const inv_s5 = @sqrt(5.0);
                for (0..r) |row| for (0..n) |ch| {
                    const f = @as(f64, self.f[1][row * n + ch]);
                    const h2 = if (row >= 1) @as(f64, self.f[1][(row - 1) * n + ch]) else @as(f64, self.f[0][2 * n + ch]);
                    const h1 = if (row >= 2) @as(f64, self.f[1][(row - 2) * n + ch]) else @as(f64, self.f[0][(row + 1) * n + ch]);
                    const h0 = if (row >= 3) @as(f64, self.f[1][(row - 3) * n + ch]) else @as(f64, self.f[0][row * n + ch]);
                    const w = self.f[2][ch * 4 ..][0..4];
                    const sum = f + w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * f;
                    want[row * n + ch] = bf(sum / inv_s5);
                    mag[row * n + ch] = @abs(f) + @abs(w[0] * h0) + @abs(w[1] * h1) + @abs(w[2] * h2) + @abs(w[3] * f);
                };
            },
            .mlp_partial_widen => {
                for (0..r * n) |i| {
                    want[i] = bf(@as(f64, self.f[0][i]) + @as(f64, self.f[1][i]));
                    mag[i] = @abs(@as(f64, self.f[0][i])) + @abs(@as(f64, self.f[1][i]));
                }
            },
            .dspark_kappa => {
                const streams = k;
                for (0..r) |row| for (0..streams) |s| for (0..RNN_W) |ch| {
                    var sum: f64 = self.f[3][ch];
                    var mg: f64 = @abs(sum);
                    const wy = self.f[2][ch * RNN_COLS + 512 ..][0..H];
                    const wf = self.f[2][ch * RNN_COLS + 512 + H ..][0..H];
                    const yr = self.f[0][(s * r + row) * H ..][0..H];
                    const fr = self.f[1][s * H ..][0..H];
                    for (0..H) |d| {
                        const ty = @as(f64, yr[d]) * @as(f64, wy[d]);
                        const tfv = @as(f64, fr[d]) * @as(f64, wf[d]);
                        sum += ty + tfv;
                        mg += @abs(ty) + @abs(tfv);
                    }
                    want[(row * streams + s) * RNN_W + ch] = sum;
                    mag[(row * streams + s) * RNN_W + ch] = mg;
                };
            },
            .q4_gemm_8, .q4_gemm_16 => {
                const ng = k / 64;
                for (0..r) |row| for (0..n) |col| {
                    var sum: f64 = 0;
                    var mg: f64 = 0;
                    for (0..k) |d| {
                        const grp = d / 64;
                        const u = self.u16s[col * (k / 4) + (d / 4)];
                        const nib: f64 = @floatFromInt((u >> @intCast((d % 4) * 4)) & 0xf);
                        const sc: f64 = @floatCast(@as(f16, @floatCast(self.f[1][col * ng + grp])));
                        const bi: f64 = @floatCast(@as(f16, @floatCast(self.f[2][col * ng + grp])));
                        const wv: f64 = @floatCast(@as(f16, @floatCast(sc * nib + bi)));
                        const xv: f64 = @floatCast(@as(f16, @floatCast(self.f[0][row * k + d])));
                        const term = xv * wv;
                        sum += term;
                        mg += @abs(term);
                    }
                    want[row * n + col] = bf(sum);
                    mag[row * n + col] = mg;
                };
            },
            .attn_gqa2 => {
                const ring: usize = 64;
                const scale: f64 = 1.0 / @sqrt(@as(f64, HEAD_DIM));
                const log2e: f64 = 1.4426950408889634;
                const o_len = r * HEADS * HEAD_DIM;
                for (0..r) |row| {
                    const pos = n - r + row;
                    const lo = if (k > 0 and pos + 1 > k) pos + 1 - k else 0;
                    for (0..HEADS) |h| {
                        const kvh = h / 6;
                        const qv = self.f[0][(row * HEADS + h) * HEAD_DIM ..][0..HEAD_DIM];
                        const rv = self.f[3][(row * HEADS + h) * D_REL ..][0..D_REL];
                        var acc: [HEAD_DIM]f64 = @splat(0);
                        var top: f64 = -std.math.inf(f64);
                        var total: f64 = 0;
                        for (lo..pos + 1) |kp| {
                            const kv = self.f[1][(kvh * ring + (kp % ring)) * HEAD_DIM ..][0..HEAD_DIM];
                            const vv = self.f[2][(kvh * ring + (kp % ring)) * HEAD_DIM ..][0..HEAD_DIM];
                            var ds: f64 = 0;
                            for (0..HEAD_DIM) |d| ds += @as(f64, qv[d]) * @as(f64, kv[d]);
                            var bias: f64 = 0;
                            if (pos - kp < EXTENT) {
                                for (0..D_REL) |j| bias += @as(f64, rv[j]) * @as(f64, self.f[4][j * EXTENT + (pos - kp)]);
                                bias = bf(bias);
                            }
                            const sc = (ds * scale + bias) * log2e;
                            const next = @max(top, sc);
                            const a0 = std.math.exp2(top - next);
                            const p = bf(std.math.exp2(sc - next));
                            total = total * a0 + p;
                            for (0..HEAD_DIM) |d| acc[d] = acc[d] * a0 + p * @as(f64, vv[d]);
                            top = next;
                        }
                        const ob = (row * HEADS + h) * HEAD_DIM;
                        for (0..HEAD_DIM) |d| {
                            want[ob + d] = acc[d];
                            mag[ob + d] = @max(10 * @abs(acc[d]) + 1e-4, total + 1.0);
                        }
                        const mb = o_len + (row * HEADS + h) * 2;
                        want[mb] = top;
                        want[mb + 1] = total;
                        mag[mb] = @max(10 * @abs(top) + 1e-4, 1.0);
                        mag[mb + 1] = @max(10 * @abs(total) + 1e-4, 1.0);
                    }
                }
            },
        }
    }

    pub fn simulate(self: *Probe, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try self.a.alloc(f64, out.len);
        defer self.a.free(mag);
        return self.reference(out, mag);
    }

    pub fn check(self: *Probe, gate: g.Gate) !?[]const u8 {
        const r = self.shape.rows;
        const n = self.shape.n;
        const want = try self.a.alloc(f64, r * n);
        defer self.a.free(want);
        const mag = try self.a.alloc(f64, r * n);
        defer self.a.free(mag);
        try self.reference(want, mag);
        const out_b = try self.rig.outputBytes();
        if (self.kind == .conv_static_fused) {
            for (want, mag, 0..) |w, mg, i| {
                const got = c.read(.bf16, out_b, i);
                if (c.classOf(got) != c.classOf(w)) return "conv_static_fused class differs";
                if (gate == .shapes and std.math.isFinite(w) and @abs(got - w) > 2e-2 * @max(1.0, mg)) return "conv_static_fused value differs";
            }
            const staged = std.mem.bytesAsSlice(u16, self.rig.bytes(self.aux_out, (r + 3) * n * 2));
            for (0..3 * n) |i| if (staged[i] != c.toBf16(self.f[0][i])) return "staged history mismatch";
            for (0..r * n) |i| if (staged[3 * n + i] != c.toBf16(self.f[1][i])) return "staged fresh mismatch";
            return null;
        }
        const partial_b = self.rig.bytes(self.aux_out, r * n * 4);
        for (want, 0..) |w, i| {
            const gp = c.read(.bf16, out_b, i);
            const gw = c.read(.f32, partial_b, i);
            if (c.classOf(gp) != c.classOf(w) or c.classOf(gw) != c.classOf(w)) return "mlp_partial_widen class differs";
            if (gate == .shapes and std.math.isFinite(w) and (gp != w or gw != w)) return "mlp_partial_widen bits differ";
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,

    fn add(s: *Suite, kind: Kind, ctl: ?controls.F32Control, only: ?[]const u8) !void {
        const name = if (ctl) |ct| controls.f32Name(ct) else Probe.label(kind);
        if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) return;
        const p = try s.a.create(Probe);
        errdefer s.a.destroy(p);
        p.* = try Probe.init(s.a, s.device, s.queue, kind, ctl);
        errdefer p.deinit();
        try s.probes.append(s.a, p);
        try s.kernels.append(s.a, p.kernel());
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        if (!s.device.tensorUnits()) return;
        for (std.enums.values(Kind)) |kind| try s.add(kind, null, only);
        try s.add(.conv_static_fused, .conv_static_div, only);
        try s.add(.mlp_partial_widen, .mlp_partial_drop, only);
        try s.add(.q4_gemm_8, .q4_drop_bias, only);
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
