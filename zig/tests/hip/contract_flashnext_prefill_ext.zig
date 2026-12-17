//! Extended prepare/run fixtures for gfx12 GDN WY recurrence/state and QSA indexer/attention contracts.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");

const c = core.contract.spec;
const g = core.contract.gates;
const gdn = hip.launches.gdn_wy;
const qsa = hip.launches.flashnext_qsa;

const gdn_d: usize = 128;
const gdn_eps: f32 = 1e-6;
const inv_sqrt_d: f32 = 0.08838834764831844;
const qsa_kv_heads: usize = 2;
const qsa_dims: usize = 256;
const qsa_top: usize = 16;
const qsa_ratio: usize = 4;
const qsa_stride: usize = qsa_top * qsa_ratio + qsa_ratio;
const qsa_max_union: c_int = 128;
const qsa_parts: usize = 4;
const qsa_scale: f32 = 1.0 / 16.0;
const idx_heads: usize = 4;
const idx_dims: usize = 128;
const idx_blocks: usize = 128;

fn unit(rng: std.Random) f32 {
    return rng.float(f32) * 2.0 - 1.0;
}

fn randBf16(a: std.mem.Allocator, rng: std.Random, n: usize, scale: f32, bias: f32) ![]u16 {
    const out = try a.alloc(u16, n);
    for (out) |*v| v.* = c.toBf16(unit(rng) * scale + bias);
    return out;
}

fn randF32(a: std.mem.Allocator, rng: std.Random, n: usize, scale: f32, bias: f32) ![]f32 {
    const out = try a.alloc(f32, n);
    for (out) |*v| v.* = unit(rng) * scale + bias;
    return out;
}

fn dtoD(r: *const hip.Runtime, s: hip.Stream, dst: u64, src: u64, len: usize) !void {
    try s.synchronize();
    try hip.runtime.check(r.api.hipMemcpyDtoD(@ptrFromInt(dst), @ptrFromInt(src), len));
}

fn fillByte(r: *const hip.Runtime, s: hip.Stream, dst: u64, byte: u8, len: usize) !void {
    try s.synchronize();
    try hip.runtime.check(r.api.hipMemset(@ptrFromInt(dst), byte, len));
}

pub fn prepare(self: anytype, shape: c.Shape, _: g.Fill, rng: std.Random) !bool {
    const a = self.arena.allocator();
    const extra: usize = @intFromBool(self.reg.activeFault() == .shifted);
    switch (self.reg.kind) {
        .gdn_wy_out, .gdn_wy_state => {
            if (!gdn.fits(shape.rows, shape.k, shape.n, gdn_d, gdn_d, 4, 2)) return false;
            const kw = shape.k * gdn_d;
            const vw = shape.n * gdn_d;
            const ch = 2 * kw + vw;
            const qw = try a.alloc(f32, gdn_d);
            const kw_w = try a.alloc(f32, gdn_d);
            @memset(qw, inv_sqrt_d * inv_sqrt_d);
            @memset(kw_w, inv_sqrt_d);
            const alog = try a.alloc(f32, shape.n);
            for (alog, 0..) |*v, h| v.* = @floatCast(-0.7 + 2.7 * @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(shape.n)));
            self.in[0] = try self.rig.input(std.mem.sliceAsBytes(try randBf16(a, rng, (shape.rows + extra) * ch, 0.8, 0)));
            self.in[1] = try self.rig.input(std.mem.sliceAsBytes(try randBf16(a, rng, shape.rows * vw, 1.5, 0)));
            self.in[2] = try self.rig.input(std.mem.sliceAsBytes(try randBf16(a, rng, shape.rows * shape.n, 1.0, -2.0)));
            self.in[3] = try self.rig.input(std.mem.sliceAsBytes(try randBf16(a, rng, shape.rows * shape.n, 1.5, 0)));
            self.in[4] = try self.rig.input(std.mem.sliceAsBytes(try randF32(a, rng, ch * 4, 0.5, 0)));
            self.in[5] = try self.rig.input(std.mem.sliceAsBytes(try randF32(a, rng, 3 * ch, 0.3, 0)));
            self.in[6] = try self.rig.input(std.mem.sliceAsBytes(qw));
            self.in[7] = try self.rig.input(std.mem.sliceAsBytes(kw_w));
            self.in[8] = try self.rig.input(std.mem.sliceAsBytes(alog));
            self.in[9] = try self.rig.input(std.mem.sliceAsBytes(try randF32(a, rng, shape.n, 0.5, -1.5)));
            self.in[10] = try self.rig.input(std.mem.sliceAsBytes(try randF32(a, rng, gdn_d, 0.4, 0.8)));
            const st_b = shape.n * gdn_d * gdn_d * 4;
            const out_b = shape.rows * vw * 2;
            self.in[11] = try self.rig.input(std.mem.sliceAsBytes(try randF32(a, rng, shape.n * gdn_d * gdn_d, 0.1, 0)));
            self.scratch[0] = try self.rig.scratch(gdn.Workspace.bytesFor(shape.rows, gdn.sub_tokens, shape.k, shape.n));
            self.scratch[1] = try self.rig.scratch(3 * ch * 4);
            self.scratch[2] = try self.rig.scratch(3 * ch * 4);
            self.scratch[3] = try self.rig.scratch(shape.rows * kw * 4);
            self.scratch[4] = try self.rig.scratch(shape.rows * kw * 4);
            self.scratch[5] = try self.rig.scratch(shape.rows * vw * 4);
            self.scratch[6] = try self.rig.scratch(shape.rows * shape.n * 4);
            self.scratch[7] = try self.rig.scratch(shape.rows * shape.n * 4);
            self.scratch[8] = try self.rig.scratch(shape.rows * vw * 4);
            self.scratch[9] = try self.rig.scratch(shape.rows * vw * 4);
            if (self.reg.kind == .gdn_wy_out) {
                self.scratch[10] = try self.rig.scratch(st_b);
                self.scratch[11] = try self.rig.scratch(st_b);
                self.out_bytes = out_b;
            } else {
                self.scratch[10] = try self.rig.scratch(out_b);
                self.scratch[11] = try self.rig.scratch(out_b);
                self.out_bytes = st_b;
            }
            self.ref_out = try self.rig.scratch(self.out_bytes);
            self.got_out = try self.rig.output(self.out_bytes);
        },
        .qsa_idx_fused, .qsa_idx_prefill => {
            if (shape.rows == 0 or shape.k < idx_blocks or shape.k % 64 != 0 or shape.rows + qsa_top + 16 > shape.k) return false;
            const q16 = try randBf16(a, rng, (shape.rows + extra) * idx_heads * idx_dims, 0.25, 0);
            if (self.reg.kind == .qsa_idx_fused) {
                const q32 = try a.alloc(f32, q16.len);
                for (q32, q16) |*dst, src| dst.* = c.fromBf16(src);
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(q32));
            } else {
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(q16));
            }
            self.in[1] = try self.rig.input(std.mem.sliceAsBytes(try randBf16(a, rng, shape.k * idx_dims, 1.0, 0)));
            const comp = try a.alloc(i32, shape.rows);
            const ends = try a.alloc(i32, shape.rows);
            for (0..shape.rows) |r| {
                const nb = qsa_top + 16 + r;
                comp[r] = @intCast(nb);
                ends[r] = @intCast(nb * qsa_ratio + (r % qsa_ratio));
            }
            self.in[2] = try self.rig.input(std.mem.sliceAsBytes(comp));
            self.in[3] = try self.rig.input(std.mem.sliceAsBytes(ends));
            self.scratch[0] = try self.rig.scratch(shape.rows * shape.k * 4);
            self.out_bytes = shape.rows * (qsa_stride + 2) * 4;
            self.ref_out = try self.rig.scratch(self.out_bytes);
            self.got_out = try self.rig.output(self.out_bytes);
        },
        .qsa_dense_attn, .qsa_sparse_attn, .qsa_sparse_pair, .qsa_sparse_union8, .qsa_sparse_union8_fp8 => {
            if (shape.rows == 0 or shape.n == 0 or shape.n % qsa_kv_heads != 0 or shape.k < 256) return false;
            const heads = shape.n;
            const cap = shape.k;
            const q16_h = try randBf16(a, rng, (shape.rows + extra) * heads * qsa_dims, 1.5, 0);
            const q32_h = try a.alloc(f32, q16_h.len);
            for (q32_h, q16_h) |*dst, src| dst.* = c.fromBf16(src);
            self.in[0] = try self.rig.input(std.mem.sliceAsBytes(q32_h));
            self.in[1] = try self.rig.input(std.mem.sliceAsBytes(try randBf16(a, rng, qsa_kv_heads * cap * qsa_dims, 1.0, 0)));
            self.in[2] = try self.rig.input(std.mem.sliceAsBytes(try randBf16(a, rng, qsa_kv_heads * cap * qsa_dims, 1.0, 0)));
            const ids = try a.alloc(i32, shape.rows * qsa_stride);
            @memset(ids, 0);
            const cnt = try a.alloc(i32, shape.rows);
            const sp = try a.alloc(i32, shape.rows);
            const dense = self.reg.kind == .qsa_dense_attn;
            for (0..shape.rows) |r| {
                if (dense) {
                    sp[r] = 0;
                    cnt[r] = @intCast(1 + ((r * 13) % (cap - 1)));
                } else {
                    const tail = r % qsa_ratio;
                    sp[r] = 1;
                    cnt[r] = @intCast(qsa_top * qsa_ratio + tail);
                    for (0..qsa_top) |b| {
                        const blk = b * 3 + (r % 3);
                        for (0..qsa_ratio) |j| ids[r * qsa_stride + b * qsa_ratio + j] = @intCast(blk * qsa_ratio + j);
                    }
                    for (0..tail) |j| ids[r * qsa_stride + qsa_top * qsa_ratio + j] = @intCast(cap - 4 + j);
                }
            }
            self.in[3] = try self.rig.input(std.mem.sliceAsBytes(ids));
            self.in[4] = try self.rig.input(std.mem.sliceAsBytes(cnt));
            self.in[5] = try self.rig.input(std.mem.sliceAsBytes(sp));
            const n_tiles = (shape.rows + 7) / 8;
            const mu: usize = @intCast(qsa_max_union);
            self.scratch[0] = try self.rig.scratch((shape.rows + extra) * heads * qsa_dims * 2);
            self.scratch[1] = try self.rig.scratch(shape.rows * heads * qsa_parts * qsa_dims * 4);
            self.scratch[2] = try self.rig.scratch(shape.rows * heads * qsa_parts * 2 * 4);
            self.scratch[3] = try self.rig.scratch(shape.rows * 4);
            self.scratch[4] = try self.rig.scratch(n_tiles * mu * 4);
            self.scratch[5] = try self.rig.scratch(n_tiles * mu);
            self.scratch[6] = try self.rig.scratch(n_tiles * 4);
            self.scratch[7] = try self.rig.scratch(n_tiles * 32 * 4);
            self.scratch[8] = try self.rig.scratch(n_tiles * 32);
            self.scratch[9] = try self.rig.scratch(n_tiles * 4);
            self.scratch[10] = try self.rig.scratch(shape.rows * 4);
            if (self.reg.kind == .qsa_sparse_union8_fp8) {
                self.scratch[11] = try self.rig.scratch((shape.rows + extra) * heads * qsa_dims);
                self.scratch[12] = try self.rig.scratch((shape.rows + extra) * heads * 4);
                self.scratch[13] = try self.rig.scratch(qsa_kv_heads * cap * qsa_dims);
                self.scratch[14] = try self.rig.scratch(qsa_kv_heads * cap * 4);
                self.scratch[15] = try self.rig.scratch(qsa_kv_heads * cap * (qsa_dims + 4));
            }
            self.out_bytes = shape.rows * heads * qsa_dims * 4;
            self.ref_out = try self.rig.scratch(self.out_bytes);
            self.got_out = try self.rig.output(self.out_bytes);
        },
        else => unreachable,
    }
    return true;
}

pub fn run(self: anytype) !void {
    const st = self.rig.s.handle;
    const s = self.shape;
    const fault: u64 = @intFromBool(self.reg.activeFault() == .shifted);
    switch (self.reg.kind) {
        .gdn_wy_out, .gdn_wy_state => {
            const kw = s.k * gdn_d;
            const vw = s.n * gdn_d;
            const ch = 2 * kw + vw;
            const st_b = s.n * gdn_d * gdn_d * 4;
            const is_out = self.reg.kind == .gdn_wy_out;
            const st_ref = if (is_out) self.scratch[10] else self.ref_out;
            const st_got = if (is_out) self.scratch[11] else self.got_out;
            const out_ref = if (is_out) self.ref_out else self.scratch[10];
            const out_got = if (is_out) self.got_out else self.scratch[11];
            try dtoD(self.rig.r, self.rig.s, st_ref, self.in[11], st_b);
            try dtoD(self.rig.r, self.rig.s, st_got, self.in[11], st_b);
            try self.l.tf_gdn_prompt_prep(
                @ptrFromInt(self.in[0]),
                2,
                @ptrFromInt(self.in[4]),
                @ptrFromInt(self.in[5]),
                @ptrFromInt(self.scratch[2]),
                @ptrFromInt(self.scratch[3]),
                @ptrFromInt(self.scratch[4]),
                @ptrFromInt(self.scratch[5]),
                @ptrFromInt(self.in[6]),
                @ptrFromInt(self.in[7]),
                gdn_eps,
                @intCast(s.rows),
                @intCast(kw),
                @intCast(vw),
                4,
                @ptrFromInt(self.in[2]),
                @ptrFromInt(self.in[3]),
                @ptrFromInt(self.in[8]),
                @ptrFromInt(self.in[9]),
                @ptrFromInt(self.scratch[6]),
                @ptrFromInt(self.scratch[7]),
                @intCast(s.n),
                st,
            );
            try self.l.tf_gated_delta(@ptrFromInt(self.scratch[3]), @ptrFromInt(self.scratch[4]), @ptrFromInt(self.scratch[5]), @ptrFromInt(self.scratch[6]), @ptrFromInt(self.scratch[7]), @ptrFromInt(st_ref), @ptrFromInt(self.scratch[8]), 1, @intCast(s.rows), @intCast(s.k), @intCast(s.n), gdn_d, gdn_d, st, null);
            try self.l.tf_rms(@ptrFromInt(self.scratch[8]), @ptrFromInt(self.in[10]), @ptrFromInt(self.scratch[9]), 0, @intCast(s.rows * s.n), gdn_d, gdn_eps, st);
            try self.l.tf_gnorm_silu(@ptrFromInt(self.scratch[9]), @ptrFromInt(self.in[1]), @ptrFromInt(out_ref), 2, @intCast(s.rows * vw), 1, st);
            try gdn.prefill(self.l, .{ .qkv = self.in[0] + fault * ch * 2, .cw = self.in[4], .cst = self.in[5], .nst = self.scratch[1], .qw = self.in[6], .kw_w = self.in[7], .qk_eps = gdn_eps, .a_in = self.in[2], .b_in = self.in[3], .a_log = self.in[8], .dt_bias = self.in[9], .state = st_got, .norm_w = self.in[10], .z = self.in[1], .out = out_got, .norm_eps = gdn_eps, .sigmoid_gate = true, .kind = 2, .length = s.rows, .key_heads = s.k, .value_heads = s.n, .scratch = self.scratch[0] }, st);
        },
        .qsa_idx_fused, .qsa_idx_prefill => {
            try fillByte(self.rig.r, self.rig.s, self.ref_out, 0x5a, self.out_bytes);
            try fillByte(self.rig.r, self.rig.s, self.got_out, 0x5a, self.out_bytes);
            const ids_b = s.rows * qsa_stride * 4;
            const cnt_b = s.rows * 4;
            const rc = self.ref_out + ids_b;
            const rs = rc + cnt_b;
            const gc = self.got_out + ids_b;
            const gs = gc + cnt_b;
            if (self.reg.kind == .qsa_idx_fused) {
                try self.l.fn_idx_scores_bf16(@ptrFromInt(self.in[0]), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), @ptrFromInt(self.scratch[0]), 2, @intCast(s.rows), idx_heads, idx_dims, @intCast(s.k), @intCast(s.k), qsa_top, st);
                try self.l.fn_idx_select(@ptrFromInt(self.scratch[0]), @intCast(s.k), @ptrFromInt(self.in[2]), @ptrFromInt(self.in[3]), @ptrFromInt(self.ref_out), qsa_stride, @ptrFromInt(rc), @ptrFromInt(rs), @intCast(s.rows), qsa_top, qsa_ratio, st);
                try qsa.idxPrefillWmma12Fused(self.l, @ptrFromInt(self.in[0] + fault * idx_heads * idx_dims * 4), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), @ptrFromInt(self.in[3]), @ptrFromInt(self.got_out), qsa_stride, @ptrFromInt(gc), @ptrFromInt(gs), 2, @intCast(s.rows), qsa_top, qsa_ratio, false, st);
            } else {
                try qsa.idxPrefillWmma12Fused(self.l, @ptrFromInt(self.in[0]), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), @ptrFromInt(self.in[3]), @ptrFromInt(self.ref_out), qsa_stride, @ptrFromInt(rc), @ptrFromInt(rs), 2, @intCast(s.rows), qsa_top, qsa_ratio, true, st);
                try qsa.idxPrefillWmma12(self.l, @ptrFromInt(self.in[0] + fault * idx_heads * idx_dims * 2), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), @ptrFromInt(self.in[3]), @ptrFromInt(self.got_out), qsa_stride, @ptrFromInt(gc), @ptrFromInt(gs), 2, @intCast(s.rows), qsa_top, qsa_ratio, true, @ptrFromInt(self.scratch[0]), @intCast(s.k), .expanded, st);
            }
        },
        .qsa_dense_attn, .qsa_sparse_attn, .qsa_sparse_pair, .qsa_sparse_union8, .qsa_sparse_union8_fp8 => {
            const heads = s.n;
            const cap = s.k;
            const q_rows = s.rows + @as(usize, @intCast(fault));
            try qsa.packQ16(self.l, @ptrFromInt(self.in[0]), @ptrFromInt(self.scratch[0]), 2, @intCast(q_rows * heads * qsa_dims), st);
            const q16_got = self.scratch[0] + fault * heads * qsa_dims * 2;
            if (self.reg.kind == .qsa_sparse_union8_fp8) {
                try qsa.buildUnion8(self.l, @ptrFromInt(self.in[3]), qsa_stride, @ptrFromInt(self.in[4]), @ptrFromInt(self.in[5]), null, @ptrFromInt(self.scratch[4]), @ptrFromInt(self.scratch[5]), @ptrFromInt(self.scratch[6]), @ptrFromInt(self.scratch[7]), @ptrFromInt(self.scratch[8]), @ptrFromInt(self.scratch[9]), @ptrFromInt(self.scratch[10]), @intCast(s.rows), qsa_top, qsa_max_union, 0, st);
                try qsa.sparseUnion8Wmma12(self.l, @ptrFromInt(self.scratch[0]), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), 2, null, @ptrFromInt(self.scratch[4]), @ptrFromInt(self.scratch[5]), @ptrFromInt(self.scratch[6]), @ptrFromInt(self.scratch[7]), @ptrFromInt(self.scratch[8]), @ptrFromInt(self.scratch[9]), null, null, @ptrFromInt(self.ref_out), @intCast(s.rows), @intCast(heads), qsa_kv_heads, qsa_dims, @intCast(cap), qsa_scale, qsa_max_union, 0, st);
                const v_sc = self.scratch[15] + qsa_kv_heads * cap * qsa_dims;
                try qsa.quantKvFp8(self.l, @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), @ptrFromInt(self.scratch[13]), @ptrFromInt(self.scratch[14]), @ptrFromInt(self.scratch[15]), @ptrFromInt(v_sc), 2, qsa_kv_heads, @intCast(cap), @intCast(cap), st);
                try qsa.quantQFp8(self.l, @ptrFromInt(self.scratch[0]), @ptrFromInt(self.scratch[11]), @ptrFromInt(self.scratch[12]), 2, @intCast(q_rows * heads), st);
                try qsa.sparseUnion8Wmma12Fp8(self.l, @ptrFromInt(self.scratch[11] + fault * heads * qsa_dims), @ptrFromInt(self.scratch[12] + fault * heads * 4), @ptrFromInt(self.scratch[13]), @ptrFromInt(self.scratch[14]), @ptrFromInt(self.scratch[15]), @ptrFromInt(v_sc), 2, null, @ptrFromInt(self.scratch[4]), @ptrFromInt(self.scratch[5]), @ptrFromInt(self.scratch[6]), @ptrFromInt(self.scratch[7]), @ptrFromInt(self.scratch[8]), @ptrFromInt(self.scratch[9]), null, null, @ptrFromInt(self.got_out), @intCast(s.rows), @intCast(heads), qsa_kv_heads, qsa_dims, @intCast(cap), qsa_scale, qsa_max_union, 0, st);
                return;
            }
            try self.l.fn_sparse_attention_scalar(@ptrFromInt(self.in[0]), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), 2, @ptrFromInt(self.in[3]), qsa_stride, @ptrFromInt(self.in[4]), @ptrFromInt(self.in[5]), @ptrFromInt(self.scratch[1]), @ptrFromInt(self.scratch[2]), @ptrFromInt(self.ref_out), @intCast(s.rows), @intCast(heads), qsa_kv_heads, qsa_dims, @intCast(cap), qsa_scale, qsa_parts, st);
            switch (self.reg.kind) {
                .qsa_dense_attn => try qsa.denseAttnWmma12(self.l, @ptrFromInt(q16_got), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), 2, @ptrFromInt(self.in[4]), @ptrFromInt(self.in[5]), null, null, @ptrFromInt(self.got_out), @intCast(s.rows), @intCast(heads), qsa_kv_heads, qsa_dims, @intCast(cap), qsa_scale, st),
                .qsa_sparse_attn => try qsa.sparseAttnWmma12(self.l, @ptrFromInt(q16_got), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), 2, @ptrFromInt(self.in[3]), qsa_stride, @ptrFromInt(self.in[4]), @ptrFromInt(self.in[5]), null, null, @ptrFromInt(self.got_out), @intCast(s.rows), @intCast(heads), qsa_kv_heads, qsa_dims, @intCast(cap), qsa_scale, true, false, true, st),
                .qsa_sparse_pair => try qsa.sparsePairWmma12(self.l, .{ .q16 = @ptrFromInt(q16_got), .k = @ptrFromInt(self.in[1]), .v = @ptrFromInt(self.in[2]), .cache_kind = 2, .ids = @ptrFromInt(self.in[3]), .id_stride = qsa_stride, .count = @ptrFromInt(self.in[4]), .sparse = @ptrFromInt(self.in[5]), .qg = null, .suh = null, .out = @ptrFromInt(self.got_out), .rows = @intCast(s.rows), .heads = @intCast(heads), .kv_heads = qsa_kv_heads, .dims = qsa_dims, .cap = @intCast(cap), .scale = qsa_scale, .top = qsa_top, .row_phase = 0 }, st),
                .qsa_sparse_union8 => {
                    try qsa.clusterRows(self.l, @ptrFromInt(self.in[3]), qsa_stride, @ptrFromInt(self.in[5]), @ptrFromInt(self.scratch[3]), @intCast(s.rows), qsa_top, st);
                    try qsa.buildUnion8(self.l, @ptrFromInt(self.in[3]), qsa_stride, @ptrFromInt(self.in[4]), @ptrFromInt(self.in[5]), @ptrFromInt(self.scratch[3]), @ptrFromInt(self.scratch[4]), @ptrFromInt(self.scratch[5]), @ptrFromInt(self.scratch[6]), @ptrFromInt(self.scratch[7]), @ptrFromInt(self.scratch[8]), @ptrFromInt(self.scratch[9]), @ptrFromInt(self.scratch[10]), @intCast(s.rows), qsa_top, qsa_max_union, 0, st);
                    try qsa.sparseUnion8Wmma12(self.l, @ptrFromInt(q16_got), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), 2, @ptrFromInt(self.scratch[3]), @ptrFromInt(self.scratch[4]), @ptrFromInt(self.scratch[5]), @ptrFromInt(self.scratch[6]), @ptrFromInt(self.scratch[7]), @ptrFromInt(self.scratch[8]), @ptrFromInt(self.scratch[9]), null, null, @ptrFromInt(self.got_out), @intCast(s.rows), @intCast(heads), qsa_kv_heads, qsa_dims, @intCast(cap), qsa_scale, qsa_max_union, 0, st);
                    try qsa.sparseAttnWmma12(self.l, @ptrFromInt(q16_got), @ptrFromInt(self.in[1]), @ptrFromInt(self.in[2]), 2, @ptrFromInt(self.in[3]), qsa_stride, @ptrFromInt(self.in[4]), @ptrFromInt(self.scratch[10]), null, null, @ptrFromInt(self.got_out), @intCast(s.rows), @intCast(heads), qsa_kv_heads, qsa_dims, @intCast(cap), qsa_scale, true, false, true, st);
                },
                else => unreachable,
            }
        },
        else => unreachable,
    }
}
