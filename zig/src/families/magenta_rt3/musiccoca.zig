//! Native pure-Zig MusicCoCa text style embedder + 12-level RVQ reading Google's .tflite FlatBuffers directly.
const std = @import("std");
const spm = @import("spm.zig");
const mapper_mod = @import("musiccoca_mapper.zig");

pub const WeightedPrompt = struct { text: []const u8, weight: f32 = 1.0 };

pub const max_seq: usize = 128;
pub const dim: usize = 768;
pub const ffn_dim: usize = 3072;
pub const num_layers: usize = 12;
pub const num_heads: usize = 12;
pub const head_dim: usize = 64;
pub const pool_head_dim: usize = 256;
pub const pool_dim: usize = 3072;
pub const rvq_levels: usize = 12;
pub const rvq_vocab: usize = 1024;

// Minimal read-only FlatBuffer helpers for TFLite Model schema.
fn u16At(b: []const u8, o: usize) u16 {
    return std.mem.readInt(u16, b[o..][0..2], .little);
}
fn u32At(b: []const u8, o: usize) u32 {
    return std.mem.readInt(u32, b[o..][0..4], .little);
}
fn i32At(b: []const u8, o: usize) i32 {
    return std.mem.readInt(i32, b[o..][0..4], .little);
}

fn fieldOff(b: []const u8, tbl: usize, idx: usize) ?usize {
    const vt_rel = i32At(b, tbl);
    const vt: usize = @intCast(@as(i64, @intCast(tbl)) - vt_rel);
    const vlen = u16At(b, vt);
    const off = 4 + idx * 2;
    if (off >= vlen) return null;
    const rel = u16At(b, vt + off);
    return if (rel == 0) null else tbl + rel;
}

const VecInfo = struct { base: usize, len: usize };

fn vecAt(b: []const u8, pos: usize) VecInfo {
    const p = pos + u32At(b, pos);
    return .{ .base = p + 4, .len = u32At(b, p) };
}

fn tblElem(b: []const u8, v: VecInfo, i: usize) usize {
    const at = v.base + i * 4;
    return at + u32At(b, at);
}

fn i32Elem(b: []const u8, v: VecInfo, i: usize) i32 {
    return i32At(b, v.base + i * 4);
}

fn tensorF32(b: []const u8, bufs: VecInfo, tensors: VecInfo, ti: usize, expected_len: usize) ![]const f32 {
    const t = tblElem(b, tensors, ti);
    const bi_pos = fieldOff(b, t, 2) orelse return error.MissingBuffer;
    const bi = u32At(b, bi_pos);
    const buf_tbl = tblElem(b, bufs, bi);
    const dpos = fieldOff(b, buf_tbl, 0) orelse return error.EmptyBuffer;
    const dv = vecAt(b, dpos);
    if (dv.len != expected_len * 4) return error.WrongTensorSize;
    const raw = b[dv.base..][0..dv.len];
    return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(raw)));
}

const Layer = struct {
    ln1_s: []const f32,
    ln1_b: []const f32,
    wq: []const f32,
    bq: []const f32,
    wk: []const f32,
    bk: []const f32,
    wv: []const f32,
    bv: []const f32,
    wo: []const f32,
    bo: []const f32,
    ln2_s: []const f32,
    ln2_b: []const f32,
    w1: []const f32,
    b1: []const f32,
    w2: []const f32,
    b2: []const f32,
};

pub const MusicCoCa = struct {
    gpa: std.mem.Allocator,
    tok: spm.Tokenizer,
    mapper: ?mapper_mod.Mapper = null,
    te_raw: []align(4) u8,
    rvq_raw: []align(4) u8,
    embed_table: []const f32, // [16000, 768]
    pos_emb: []const f32, // [128, 768]
    layers: [num_layers]Layer,
    exit_s: []const f32,
    exit_b: []const f32,
    pool_q: []const f32, // [12, 256]
    pool_wk: []const f32, // [3072, 768]
    pool_bk: []const f32,
    pool_wv: []const f32, // [3072, 768]
    pool_bv: []const f32,
    pool_wo: []const f32, // [768, 3072]
    pool_bo: []const f32,
    pool_s: []const f32,
    pool_b: []const f32,
    rvq_w: [rvq_levels][]const f32, // FC weights (-2 * codebook) [1024, 768]
    rvq_b: [rvq_levels][]const f32, // FC biases (||codebook||^2) [1024]

    fn readAlignedFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]align(4) u8 {
        const tmp = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(600 * 1024 * 1024));
        defer gpa.free(tmp);
        const aligned = try gpa.alignedAlloc(u8, .@"4", tmp.len);
        @memcpy(aligned, tmp);
        return aligned;
    }

    /// Load spm.model, text_encoder.tflite, and pretrained_vector_quantizer.tflite from `dir`.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !MusicCoCa {
        var pbuf: [512]u8 = undefined;
        const spm_path = try std.fmt.bufPrint(&pbuf, "{s}/spm.model", .{dir});
        var tok = try spm.Tokenizer.loadFile(gpa, io, spm_path);
        errdefer tok.deinit();

        const te_path = try std.fmt.bufPrint(&pbuf, "{s}/text_encoder.tflite", .{dir});
        const te_raw = try readAlignedFile(gpa, io, te_path);
        errdefer gpa.free(te_raw);

        const rvq_path = try std.fmt.bufPrint(&pbuf, "{s}/pretrained_vector_quantizer.tflite", .{dir});
        const rvq_raw = try readAlignedFile(gpa, io, rvq_path);
        errdefer gpa.free(rvq_raw);

        const map_path = try std.fmt.bufPrint(&pbuf, "{s}/mapper.tflite", .{dir});
        var mapper = mapper_mod.Mapper.loadFile(gpa, io, map_path) catch null;
        errdefer if (mapper) |*m| m.deinit();

        var self = MusicCoCa{
            .gpa = gpa,
            .tok = tok,
            .mapper = mapper,
            .te_raw = te_raw,
            .rvq_raw = rvq_raw,
            .embed_table = undefined,
            .pos_emb = undefined,
            .layers = undefined,
            .exit_s = undefined,
            .exit_b = undefined,
            .pool_q = undefined,
            .pool_wk = undefined,
            .pool_bk = undefined,
            .pool_wv = undefined,
            .pool_bv = undefined,
            .pool_wo = undefined,
            .pool_bo = undefined,
            .pool_s = undefined,
            .pool_b = undefined,
            .rvq_w = undefined,
            .rvq_b = undefined,
        };
        try self.parseTextEncoder();
        try self.parseRvq();
        return self;
    }

    pub fn deinit(self: *MusicCoCa) void {
        if (self.mapper) |*m| m.deinit();
        self.tok.deinit();
        self.gpa.free(self.te_raw);
        self.gpa.free(self.rvq_raw);
    }

    pub fn hasMapper(self: *const MusicCoCa) bool {
        return self.mapper != null;
    }

    fn parseTextEncoder(self: *MusicCoCa) !void {
        const b = self.te_raw;
        const root = u32At(b, 0);
        const opcodes = vecAt(b, fieldOff(b, root, 1) orelse return error.BadTflite);
        const sgs = vecAt(b, fieldOff(b, root, 2) orelse return error.BadTflite);
        const bufs = vecAt(b, fieldOff(b, root, 4) orelse return error.BadTflite);
        const sg = tblElem(b, sgs, 0);
        const tensors = vecAt(b, fieldOff(b, sg, 0) orelse return error.BadTflite);
        const ops = vecAt(b, fieldOff(b, sg, 3) orelse return error.BadTflite);

        // Extract constant tensors by walking exact op roles: embed, 12x(LN1, K, V, Q, O, LN2, W1, W2), exitLN, pooler.
        var fcs: [75]struct { w: usize, b: usize } = undefined;
        var n_fc: usize = 0;
        var lns: [26]struct { s: usize, b: usize } = undefined;
        var n_ln: usize = 0;
        var pool_q_ti: usize = 0;

        for (0..ops.len) |oi| {
            const op = tblElem(b, ops, oi);
            const oc_idx = if (fieldOff(b, op, 0)) |p| u32At(b, p) else 0;
            const oc = tblElem(b, opcodes, oc_idx);
            const bi = if (fieldOff(b, oc, 3)) |p| i32At(b, p) else if (fieldOff(b, oc, 0)) |p| @as(i32, b[p]) else 0;
            const ins = vecAt(b, fieldOff(b, op, 1) orelse continue);
            if (bi == 7 and ins.len >= 2) {
                self.embed_table = try tensorF32(b, bufs, tensors, @intCast(i32Elem(b, ins, 1)), 16000 * dim);
            } else if (oi == 2 and bi == 0 and ins.len >= 2) {
                self.pos_emb = try tensorF32(b, bufs, tensors, @intCast(i32Elem(b, ins, 1)), max_seq * dim);
            } else if (bi == 9 and ins.len >= 3) {
                if (n_fc >= fcs.len) return error.UnexpectedTfliteGraph;
                fcs[n_fc] = .{ .w = @intCast(i32Elem(b, ins, 1)), .b = @intCast(i32Elem(b, ins, 2)) };
                n_fc += 1;
            } else if (bi == 76 and oi + 3 < ops.len) {
                // RSQRT -> MUL(x, rsqrt) -> MUL(normed, scale) -> ADD(scaled, bias).
                const mul_s = tblElem(b, ops, oi + 2);
                const add_b = tblElem(b, ops, oi + 3);
                const ins_s = vecAt(b, fieldOff(b, mul_s, 1) orelse return error.BadTflite);
                const ins_b = vecAt(b, fieldOff(b, add_b, 1) orelse return error.BadTflite);
                if (n_ln >= lns.len) return error.UnexpectedTfliteGraph;
                lns[n_ln] = .{ .s = @intCast(i32Elem(b, ins_s, 1)), .b = @intCast(i32Elem(b, ins_b, 1)) };
                n_ln += 1;
            } else if (bi == 126 and oi > ops.len - 25 and pool_q_ti == 0) {
                pool_q_ti = @intCast(i32Elem(b, ins, 0));
            }
        }
        if (n_fc != 75 or n_ln != 26 or pool_q_ti == 0) return error.UnexpectedTfliteGraph;
        for (0..num_layers) |l| {
            const f0 = l * 6;
            const n0 = l * 2;
            self.layers[l] = .{
                .ln1_s = try tensorF32(b, bufs, tensors, lns[n0].s, dim),
                .ln1_b = try tensorF32(b, bufs, tensors, lns[n0].b, dim),
                .wk = try tensorF32(b, bufs, tensors, fcs[f0 + 0].w, dim * dim),
                .bk = try tensorF32(b, bufs, tensors, fcs[f0 + 0].b, dim),
                .wv = try tensorF32(b, bufs, tensors, fcs[f0 + 1].w, dim * dim),
                .bv = try tensorF32(b, bufs, tensors, fcs[f0 + 1].b, dim),
                .wq = try tensorF32(b, bufs, tensors, fcs[f0 + 2].w, dim * dim),
                .bq = try tensorF32(b, bufs, tensors, fcs[f0 + 2].b, dim),
                .wo = try tensorF32(b, bufs, tensors, fcs[f0 + 3].w, dim * dim),
                .bo = try tensorF32(b, bufs, tensors, fcs[f0 + 3].b, dim),
                .ln2_s = try tensorF32(b, bufs, tensors, lns[n0 + 1].s, dim),
                .ln2_b = try tensorF32(b, bufs, tensors, lns[n0 + 1].b, dim),
                .w1 = try tensorF32(b, bufs, tensors, fcs[f0 + 4].w, ffn_dim * dim),
                .b1 = try tensorF32(b, bufs, tensors, fcs[f0 + 4].b, ffn_dim),
                .w2 = try tensorF32(b, bufs, tensors, fcs[f0 + 5].w, dim * ffn_dim),
                .b2 = try tensorF32(b, bufs, tensors, fcs[f0 + 5].b, dim),
            };
        }
        self.exit_s = try tensorF32(b, bufs, tensors, lns[24].s, dim);
        self.exit_b = try tensorF32(b, bufs, tensors, lns[24].b, dim);
        self.pool_q = try tensorF32(b, bufs, tensors, pool_q_ti, pool_dim);
        self.pool_wk = try tensorF32(b, bufs, tensors, fcs[72].w, pool_dim * dim);
        self.pool_bk = try tensorF32(b, bufs, tensors, fcs[72].b, pool_dim);
        self.pool_wv = try tensorF32(b, bufs, tensors, fcs[73].w, pool_dim * dim);
        self.pool_bv = try tensorF32(b, bufs, tensors, fcs[73].b, pool_dim);
        self.pool_wo = try tensorF32(b, bufs, tensors, fcs[74].w, dim * pool_dim);
        self.pool_bo = try tensorF32(b, bufs, tensors, fcs[74].b, dim);
        self.pool_s = try tensorF32(b, bufs, tensors, lns[25].s, dim);
        self.pool_b = try tensorF32(b, bufs, tensors, lns[25].b, dim);
    }

    fn parseRvq(self: *MusicCoCa) !void {
        const b = self.rvq_raw;
        const root = u32At(b, 0);
        const opcodes = vecAt(b, fieldOff(b, root, 1) orelse return error.BadTflite);
        const sgs = vecAt(b, fieldOff(b, root, 2) orelse return error.BadTflite);
        const bufs = vecAt(b, fieldOff(b, root, 4) orelse return error.BadTflite);
        const sg = tblElem(b, sgs, 0);
        const tensors = vecAt(b, fieldOff(b, sg, 0) orelse return error.BadTflite);
        const ops = vecAt(b, fieldOff(b, sg, 3) orelse return error.BadTflite);
        var lvl: usize = 0;
        for (0..ops.len) |oi| {
            const op = tblElem(b, ops, oi);
            const oc_idx = if (fieldOff(b, op, 0)) |p| u32At(b, p) else 0;
            const oc = tblElem(b, opcodes, oc_idx);
            const bi = if (fieldOff(b, oc, 3)) |p| i32At(b, p) else if (fieldOff(b, oc, 0)) |p| @as(i32, b[p]) else 0;
            if (bi == 9) {
                const ins = vecAt(b, fieldOff(b, op, 1) orelse return error.BadTflite);
                if (lvl >= rvq_levels) return error.UnexpectedTfliteGraph;
                self.rvq_w[lvl] = try tensorF32(b, bufs, tensors, @intCast(i32Elem(b, ins, 1)), rvq_vocab * dim);
                self.rvq_b[lvl] = try tensorF32(b, bufs, tensors, @intCast(i32Elem(b, ins, 2)), rvq_vocab);
                lvl += 1;
            }
        }
        if (lvl != rvq_levels) return error.UnexpectedTfliteGraph;
    }

    fn layerNormRow(x: []const f32, s: []const f32, b: []const f32, out: []f32) void {
        var mean: f64 = 0;
        for (x) |v| mean += v;
        mean /= @as(f64, @floatFromInt(x.len));
        var var_s: f64 = 0;
        for (x) |v| {
            const d = @as(f64, v) - mean;
            var_s += d * d;
        }
        const inv = 1.0 / @sqrt(var_s / @as(f64, @floatFromInt(x.len)) + 1e-6);
        for (x, s, b, out) |v, si, bi, *o| o.* = @floatCast((@as(f64, v) - mean) * inv * @as(f64, si) + @as(f64, bi));
    }

    fn linearRow(x: []const f32, w: []const f32, b: []const f32, out: []f32) void {
        const k = x.len;
        for (out, 0..) |*o, n| {
            var acc: f32 = b[n];
            const wr = w[n * k ..][0..k];
            for (0..k) |j| acc = @mulAdd(f32, x[j], wr[j], acc);
            o.* = acc;
        }
    }

    // Exact GELU via Abramowitz & Stegun erf approximation (max error < 1.5e-7).
    fn geluExact(x: f32) f32 {
        const z: f64 = @as(f64, x) * 0.7071067811865475;
        const a = @abs(z);
        const t = 1.0 / (1.0 + 0.3275911 * a);
        const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        const erfa = 1.0 - poly * @exp(-a * a);
        const erf_v = if (z < 0) -erfa else erfa;
        return @floatCast(0.5 * @as(f64, x) * (1.0 + erf_v));
    }

    /// Embed a text prompt into a raw (unnormalized) 768-d MusicCoCa vector before mapper/L2-norm.
    pub fn embedTextRaw(self: *const MusicCoCa, prompt: []const u8) ![dim]f32 {
        const raw_ids = try self.tok.encode(self.gpa, prompt);
        defer self.gpa.free(raw_ids);
        const seq_len = @min(raw_ids.len + 1, max_seq);

        const h = try self.gpa.alloc(f32, seq_len * dim);
        defer self.gpa.free(h);
        const ln = try self.gpa.alloc(f32, seq_len * dim);
        defer self.gpa.free(ln);
        const q = try self.gpa.alloc(f32, seq_len * dim);
        defer self.gpa.free(q);
        const k = try self.gpa.alloc(f32, seq_len * dim);
        defer self.gpa.free(k);
        const v = try self.gpa.alloc(f32, seq_len * dim);
        defer self.gpa.free(v);
        const ao = try self.gpa.alloc(f32, seq_len * dim);
        defer self.gpa.free(ao);
        const mid = try self.gpa.alloc(f32, ffn_dim);
        defer self.gpa.free(mid);
        var tmp_d: [dim]f32 = undefined;

        for (0..seq_len) |t| {
            const id: usize = if (t == 0) self.tok.bos_id else raw_ids[t - 1];
            const er = self.embed_table[id * dim ..][0..dim];
            const pr = self.pos_emb[t * dim ..][0..dim];
            for (0..dim) |j| h[t * dim + j] = er[j] + pr[j];
        }

        // 12 bidirectional Transformer layers over the `seq_len` valid tokens.
        var scores: [max_seq]f32 = undefined;
        for (self.layers) |ly| {
            for (0..seq_len) |t| {
                const hr = h[t * dim ..][0..dim];
                const lnr = ln[t * dim ..][0..dim];
                layerNormRow(hr, ly.ln1_s, ly.ln1_b, lnr);
                linearRow(lnr, ly.wk, ly.bk, k[t * dim ..][0..dim]);
                linearRow(lnr, ly.wv, ly.bv, v[t * dim ..][0..dim]);
                linearRow(lnr, ly.wq, ly.bq, q[t * dim ..][0..dim]);
            }
            @memset(ao, 0);
            for (0..num_heads) |hd| {
                const hoff = hd * head_dim;
                for (0..seq_len) |ti| {
                    const qr = q[ti * dim + hoff ..][0..head_dim];
                    var mx: f32 = -std.math.inf(f32);
                    for (0..seq_len) |tj| {
                        const kr = k[tj * dim + hoff ..][0..head_dim];
                        var dot: f32 = 0;
                        for (0..head_dim) |j| dot = @mulAdd(f32, qr[j], kr[j], dot);
                        const s: f32 = 50.0 * std.math.tanh(dot * 0.02);
                        scores[tj] = s;
                        if (s > mx) mx = s;
                    }
                    var denom: f32 = 0;
                    for (0..seq_len) |tj| {
                        scores[tj] = @exp(scores[tj] - mx);
                        denom += scores[tj];
                    }
                    const out_h = ao[ti * dim + hoff ..][0..head_dim];
                    for (0..seq_len) |tj| {
                        const p = scores[tj] / denom;
                        const vr = v[tj * dim + hoff ..][0..head_dim];
                        for (0..head_dim) |j| out_h[j] = @mulAdd(f32, p, vr[j], out_h[j]);
                    }
                }
            }
            for (0..seq_len) |t| {
                linearRow(ao[t * dim ..][0..dim], ly.wo, ly.bo, &tmp_d);
                for (0..dim) |j| h[t * dim + j] += tmp_d[j];
                layerNormRow(h[t * dim ..][0..dim], ly.ln2_s, ly.ln2_b, ln[t * dim ..][0..dim]);
                linearRow(ln[t * dim ..][0..dim], ly.w1, ly.b1, mid);
                for (mid) |*m| m.* = geluExact(m.*);
                linearRow(mid, ly.w2, ly.b2, &tmp_d);
                for (0..dim) |j| h[t * dim + j] += tmp_d[j];
            }
        }

        // exit_stack/ln + contrastive_txt_pooler (12 heads x 256 -> 3072 -> 768 -> pool_attn_ln).
        for (0..seq_len) |t| layerNormRow(h[t * dim ..][0..dim], self.exit_s, self.exit_b, ln[t * dim ..][0..dim]);
        const pk = try self.gpa.alloc(f32, seq_len * pool_dim);
        defer self.gpa.free(pk);
        const pv = try self.gpa.alloc(f32, seq_len * pool_dim);
        defer self.gpa.free(pv);
        for (0..seq_len) |t| {
            linearRow(ln[t * dim ..][0..dim], self.pool_wk, self.pool_bk, pk[t * pool_dim ..][0..pool_dim]);
            linearRow(ln[t * dim ..][0..dim], self.pool_wv, self.pool_bv, pv[t * pool_dim ..][0..pool_dim]);
        }
        var pooled: [pool_dim]f32 = @splat(0);
        for (0..num_heads) |hd| {
            const hoff = hd * pool_head_dim;
            const qr = self.pool_q[hoff..][0..pool_head_dim];
            var mx: f32 = -std.math.inf(f32);
            for (0..seq_len) |tj| {
                const kr = pk[tj * pool_dim + hoff ..][0..pool_head_dim];
                var dot: f32 = 0;
                for (0..pool_head_dim) |j| dot = @mulAdd(f32, qr[j], kr[j], dot);
                scores[tj] = dot;
                if (dot > mx) mx = dot;
            }
            var denom: f32 = 0;
            for (0..seq_len) |tj| {
                scores[tj] = @exp(scores[tj] - mx);
                denom += scores[tj];
            }
            for (0..seq_len) |tj| {
                const p = scores[tj] / denom;
                const vr = pv[tj * pool_dim + hoff ..][0..pool_head_dim];
                for (0..pool_head_dim) |j| pooled[hoff + j] = @mulAdd(f32, p, vr[j], pooled[hoff + j]);
            }
        }
        var out_raw: [dim]f32 = undefined;
        var out: [dim]f32 = undefined;
        linearRow(&pooled, self.pool_wo, self.pool_bo, &out_raw);
        layerNormRow(&out_raw, self.pool_s, self.pool_b, &out);
        return out;
    }

    pub fn l2Normalize(v: [dim]f32) [dim]f32 {
        var out = v;
        var norm2: f64 = 0;
        for (out) |x| norm2 += @as(f64, x) * @as(f64, x);
        if (norm2 <= 0) return out;
        const inv: f32 = @floatCast(1.0 / @sqrt(norm2));
        for (&out) |*x| x.* *= inv;
        return out;
    }

    /// Embed a text prompt into an L2-normalized 768-d MusicCoCa style vector (optionally via mapper.tflite).
    pub fn embedText(self: *const MusicCoCa, prompt: []const u8, use_mapper: bool, seed: u64) ![dim]f32 {
        const raw = try self.embedTextRaw(prompt);
        const mapped = if (use_mapper and self.mapper != null) self.mapper.?.map(raw, seed) else raw;
        return l2Normalize(mapped);
    }

    /// Blend weighted text prompts in L2-normalized 768-d MusicCoCa space, then re-normalize.
    pub fn embedWeighted(self: *const MusicCoCa, items: []const WeightedPrompt, use_mapper: bool, seed: u64) ![dim]f32 {
        var acc: [dim]f32 = @splat(0);
        for (items, 0..) |it, idx| {
            if (it.weight == 0 or it.text.len == 0) continue;
            const e = try self.embedText(it.text, use_mapper, seed +% idx);
            for (0..dim) |j| acc[j] = @mulAdd(f32, it.weight, e[j], acc[j]);
        }
        return l2Normalize(acc);
    }

    /// Parse comma-separated weighted prompt specs ("disco funk:0.7, jazz piano:0.3") or plain text.
    pub fn parseWeightedSpec(gpa: std.mem.Allocator, spec: []const u8) ![]WeightedPrompt {
        var list: std.ArrayList(WeightedPrompt) = .empty;
        errdefer list.deinit(gpa);
        // Only split on commas when at least one segment carries an explicit `:weight` suffix.
        var has_weights = false;
        var scan = std.mem.splitScalar(u8, spec, ',');
        while (scan.next()) |seg| {
            if (std.mem.lastIndexOfScalar(u8, seg, ':')) |col| {
                const tail = std.mem.trim(u8, seg[col + 1 ..], " \t");
                if (std.fmt.parseFloat(f32, tail) catch null != null) has_weights = true;
            }
        }
        if (!has_weights) {
            const trimmed = std.mem.trim(u8, spec, " \t");
            if (trimmed.len > 0) try list.append(gpa, .{ .text = trimmed, .weight = 1.0 });
            return list.toOwnedSlice(gpa);
        }
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |seg| {
            const s = std.mem.trim(u8, seg, " \t");
            if (s.len == 0) continue;
            if (std.mem.lastIndexOfScalar(u8, s, ':')) |col| {
                const tail = std.mem.trim(u8, s[col + 1 ..], " \t");
                if (std.fmt.parseFloat(f32, tail) catch null) |w| {
                    const txt = std.mem.trim(u8, s[0..col], " \t");
                    if (txt.len > 0) try list.append(gpa, .{ .text = txt, .weight = w });
                    continue;
                }
            }
            try list.append(gpa, .{ .text = s, .weight = 1.0 });
        }
        return list.toOwnedSlice(gpa);
    }

    /// Quantize a 768-d embedding (L2-normalized internally) into 12 MusicCoCa RVQ style tokens [0..1023].
    pub fn tokenizeEmbedding(self: *const MusicCoCa, emb: [dim]f32) [rvq_levels]i32 {
        var resid = emb;
        var norm2: f64 = 0;
        for (resid) |x| norm2 += @as(f64, x) * @as(f64, x);
        const inv: f32 = @floatCast(1.0 / @sqrt(@max(norm2, 1e-12)));
        for (&resid) |*x| x.* *= inv;

        var codes: [rvq_levels]i32 = undefined;
        for (0..rvq_levels) |l| {
            const w = self.rvq_w[l]; // -2 * codebook
            const b = self.rvq_b[l]; // ||codebook||^2
            var best_d: f32 = std.math.inf(f32);
            var best_c: usize = 0;
            for (0..rvq_vocab) |c| {
                var d: f32 = b[c];
                const wr = w[c * dim ..][0..dim];
                for (0..dim) |j| d = @mulAdd(f32, resid[j], wr[j], d);
                if (d < best_d) {
                    best_d = d;
                    best_c = c;
                }
            }
            codes[l] = @intCast(best_c);
            const chosen = w[best_c * dim ..][0..dim];
            // Subtract codebook vector (= -0.5 * w[best_c]) from residual.
            for (0..dim) |j| resid[j] += 0.5 * chosen[j];
        }
        return codes;
    }

    /// End-to-end text prompt (or weighted spec) -> 12 MusicCoCa RVQ style tokens.
    pub fn encodePrompt(self: *const MusicCoCa, prompt: []const u8) ![rvq_levels]i32 {
        return self.encodePromptOpts(prompt, self.mapper != null, 0);
    }

    pub fn encodePromptOpts(self: *const MusicCoCa, prompt: []const u8, use_mapper: bool, seed: u64) ![rvq_levels]i32 {
        const items = try parseWeightedSpec(self.gpa, prompt);
        defer self.gpa.free(items);
        if (items.len == 0) return error.EmptyPrompt;
        const emb = try self.embedWeighted(items, use_mapper, seed);
        return self.tokenizeEmbedding(emb);
    }
};

test "MusicCoCa exact GELU and weighted prompt parser" {
    const t = std.testing;
    try t.expectApproxEqAbs(@as(f32, 0.0), MusicCoCa.geluExact(0.0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.8413447), MusicCoCa.geluExact(1.0), 1e-5);
    try t.expectApproxEqAbs(@as(f32, -0.1586553), MusicCoCa.geluExact(-1.0), 1e-5);

    const plain = try MusicCoCa.parseWeightedSpec(t.allocator, "warm, mellow jazz piano");
    defer t.allocator.free(plain);
    try t.expectEqual(@as(usize, 1), plain.len);
    try t.expectEqualStrings("warm, mellow jazz piano", plain[0].text);

    const blend = try MusicCoCa.parseWeightedSpec(t.allocator, "disco funk:0.7, jazz piano:0.3");
    defer t.allocator.free(blend);
    try t.expectEqual(@as(usize, 2), blend.len);
    try t.expectEqualStrings("disco funk", blend[0].text);
    try t.expectApproxEqAbs(@as(f32, 0.7), blend[0].weight, 1e-6);
    try t.expectEqualStrings("jazz piano", blend[1].text);
    try t.expectApproxEqAbs(@as(f32, 0.3), blend[1].weight, 1e-6);
}
