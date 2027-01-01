//! LLaDA3.0 CUDA native Self-Spec Block Diffusion drafter (BiKDA + bidirectional MLA + TVCE CorrectionHead).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const weights = @import("weights.zig");
const graph = @import("graph.zig");
const state = @import("state.zig");
const block_mla = @import("block_mla.zig");
const block_ffn = @import("block_ffn.zig");
const forward = @import("forward.zig");
const corr = @import("llada3_correction.zig");

const Config = config.Config;
const Ops = graph.Ops;
const glue = graph.glue;
const latent = graph.latent;
const ops = graph.ops;
const kw = state.cache_width;
const lw = 512;

pub const prior = [_]f64{ 0.88, 0.84, 0.82, 0.80, 0.78, 0.76, 0.75, 0.74, 0.73, 0.72, 0.71, 0.70, 0.69, 0.68, 0.67 };

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn align32(n: usize) usize {
    return std.mem.alignForward(usize, n, 32);
}

/// Single-allocation host scratch for LLaDA3 CUDA self-spec (eliminates partial-allocation leaks in init).
pub const HostScratch = struct {
    buf: []align(32) u8,
    sl_ids: []u32,
    sl_lp: []f32,
    hidden: []u16,
    emb: []u16,
    ctx_in: []u16,
    tok_in: []u16,
    key_in: []u16,
    tok_norms: []f32,
    ctx_bf: []u16,
    tok_bf: []u16,
    gate_bf: []u16,
    ctx_f32: []f32,
    tok_f32: []f32,
    gate_f32: []f32,
    key_bf: []u16,

    fn sliceAs(comptime T: type, buf: []align(32) u8, off: *usize, count: usize) []T {
        const bytes = count * @sizeOf(T);
        const raw: []align(@alignOf(T)) u8 = @alignCast(buf[off.* .. off.* + bytes]);
        off.* += align32(bytes);
        return std.mem.bytesAsSlice(T, raw);
    }

    pub fn init(gpa: std.mem.Allocator, width: usize) !HostScratch {
        const max_n: usize = corr.max_drafts;
        const max_gather: usize = 2 + (max_n - 1) * corr.pool_size;
        const max_tok: usize = 2 + (max_n - 2) * corr.pool_size;
        const max_key: usize = (max_n - 1) * corr.pool_size;
        const gh3: usize = 3 * corr.gru_hidden;
        const kd: usize = corr.key_dim;
        const total =
            align32(max_n * corr.pool_size * 4) + align32(max_n * corr.pool_size * 4) +
            align32(max_n * width * 2) + align32(max_gather * width * 2) +
            align32((max_n - 1) * width * 2) + align32(max_tok * width * 2) +
            align32(max_key * width * 2) + align32(max_tok * 4) +
            align32((max_n - 1) * gh3 * 2) + align32(max_tok * gh3 * 2) +
            align32((max_n - 1) * kd * 2) + align32((max_n - 1) * gh3 * 4) +
            align32(max_tok * gh3 * 4) + align32((max_n - 1) * kd * 4) +
            align32(max_key * kd * 2);
        const buf = try gpa.alignedAlloc(u8, .@"32", total);
        var off: usize = 0;
        const hs: HostScratch = .{
            .buf = buf,
            .sl_ids = sliceAs(u32, buf, &off, max_n * corr.pool_size),
            .sl_lp = sliceAs(f32, buf, &off, max_n * corr.pool_size),
            .hidden = sliceAs(u16, buf, &off, max_n * width),
            .emb = sliceAs(u16, buf, &off, max_gather * width),
            .ctx_in = sliceAs(u16, buf, &off, (max_n - 1) * width),
            .tok_in = sliceAs(u16, buf, &off, max_tok * width),
            .key_in = sliceAs(u16, buf, &off, max_key * width),
            .tok_norms = sliceAs(f32, buf, &off, max_tok),
            .ctx_bf = sliceAs(u16, buf, &off, (max_n - 1) * gh3),
            .tok_bf = sliceAs(u16, buf, &off, max_tok * gh3),
            .gate_bf = sliceAs(u16, buf, &off, (max_n - 1) * kd),
            .ctx_f32 = sliceAs(f32, buf, &off, (max_n - 1) * gh3),
            .tok_f32 = sliceAs(f32, buf, &off, max_tok * gh3),
            .gate_f32 = sliceAs(f32, buf, &off, (max_n - 1) * kd),
            .key_bf = sliceAs(u16, buf, &off, max_key * kd),
        };
        std.debug.assert(off == total);
        return hs;
    }

    pub fn deinit(self: *HostScratch, gpa: std.mem.Allocator) void {
        gpa.free(self.buf);
    }
};

fn readF32Tensor(gpa: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8, expected: usize) ![]f32 {
    const t = try ck.get(name);
    if (t.dtype != .f32 or t.numel() != expected) return error.UnexpectedTensor;
    const out = try gpa.alloc(f32, expected);
    @memcpy(std.mem.sliceAsBytes(out), t.bytes);
    return out;
}

fn packF32Matrix(
    gpa: std.mem.Allocator,
    store: *weights.Store,
    stream: cuda.Stream,
    pack: *const cuda.modelopt.Packer,
    src_f32: []const f32,
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_off: usize,
    name: []const u8,
) !weights.Proj {
    const host_bf = try gpa.alloc(u16, rows * cols);
    defer gpa.free(host_bf);
    for (0..rows) |r| {
        const s = src_f32[r * row_stride + col_off ..][0..cols];
        const d = host_bf[r * cols ..][0..cols];
        for (s, d) |v, *out| out.* = corr.f32ToBf16(v);
    }
    var stage = try weights.uploaded(store.d, std.mem.sliceAsBytes(host_bf));
    defer if (weights.drains(stream)) stage.free();
    const dst = try store.alloc(cuda.modelopt.padded(rows) * cols * 2, name);
    try pack.bf16Lane(stream, stage.ptr, dst, rows, cols);
    try stream.synchronize();
    return .{ .bf16 = cuda.modelopt.bf16Weight(dst, rows, cols) };
}

pub const CorrWeights = struct {
    store: weights.Store,
    token_w: weights.Proj,
    context_w: weights.Proj,
    gate_w: weights.Proj,
    key_w: weights.Proj,
    host: corr.HostWeights,

    pub fn load(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        stream: cuda.Stream,
        pack: *const cuda.modelopt.Packer,
        ck: *core.Checkpoint,
        c: *const Config,
    ) !?CorrWeights {
        if (!c.has_correction_head or !ck.has("correction_head.gru.weight_ih_l0")) return null;
        const D: usize = c.hidden;
        const gh: usize = corr.gru_hidden;
        const kd: usize = corr.key_dim;

        const ih = try readF32Tensor(gpa, ck, "correction_head.gru.weight_ih_l0", 3 * gh * 2 * D);
        defer gpa.free(ih);
        const gate_f = try readF32Tensor(gpa, ck, "correction_head.gate.weight", kd * D);
        defer gpa.free(gate_f);
        const key_f = try readF32Tensor(gpa, ck, "correction_head.key.weight", kd * D);
        defer gpa.free(key_f);

        var store: weights.Store = .{ .gpa = gpa, .d = d };
        errdefer store.drop(weights.drains(stream));
        const token_w = try packF32Matrix(gpa, &store, stream, pack, ih, 3 * gh, D, 2 * D, 0, "corr.token_w");
        const context_w = try packF32Matrix(gpa, &store, stream, pack, ih, 3 * gh, D, 2 * D, D, "corr.context_w");
        const gate_w = try packF32Matrix(gpa, &store, stream, pack, gate_f, kd, D, D, 0, "corr.gate_w");
        const key_w = try packF32Matrix(gpa, &store, stream, pack, key_f, kd, D, D, 0, "corr.key_w");

        const weight_hh = try readF32Tensor(gpa, ck, "correction_head.gru.weight_hh_l0", 3 * gh * gh);
        errdefer gpa.free(weight_hh);
        const proj_raw = try readF32Tensor(gpa, ck, "correction_head.proj.weight", kd * gh);
        errdefer gpa.free(proj_raw);
        for (proj_raw) |*v| v.* = corr.roundBf16(v.*);
        const gate_bias = try readF32Tensor(gpa, ck, "correction_head.gate.bias", kd);
        errdefer gpa.free(gate_bias);
        for (gate_bias) |*v| v.* = corr.roundBf16(v.*);

        const s0w = try readF32Tensor(gpa, ck, "correction_head.strength.0.weight", corr.strength_hidden * 4);
        defer gpa.free(s0w);
        const s0b = try readF32Tensor(gpa, ck, "correction_head.strength.0.bias", corr.strength_hidden);
        defer gpa.free(s0b);
        const s2w = try readF32Tensor(gpa, ck, "correction_head.strength.2.weight", corr.strength_hidden);
        defer gpa.free(s2w);
        const s2b = try readF32Tensor(gpa, ck, "correction_head.strength.2.bias", 1);
        defer gpa.free(s2b);

        var host: corr.HostWeights = .{
            .width = D,
            .weight_hh = weight_hh,
            .proj_bf16 = proj_raw,
            .gate_bias = gate_bias,
            .strength0_w = undefined,
            .strength0_b = undefined,
            .strength2_w = undefined,
            .strength2_b = s2b[0],
            .has_learned_power = false,
        };
        @memcpy(&host.strength0_w, s0w);
        @memcpy(&host.strength0_b, s0b);
        @memcpy(&host.strength2_w, s2w);

        if (ck.has("correction_head.scale_weight") and ck.has("correction_head.preview")) {
            const sw = try readF32Tensor(gpa, ck, "correction_head.scale_weight", corr.strength_hidden);
            defer gpa.free(sw);
            const pv = try readF32Tensor(gpa, ck, "correction_head.preview", D);
            @memcpy(&host.scale_weight, sw);
            host.preview = pv;
            host.has_learned_power = true;
        }
        std.log.info("ling(cuda): loaded LLaDA3 TVCE correction_head (width={d}, learned_power={})", .{ D, host.has_learned_power });
        return .{ .store = store, .token_w = token_w, .context_w = context_w, .gate_w = gate_w, .key_w = key_w, .host = host };
    }

    pub fn deinit(self: *CorrWeights, gpa: std.mem.Allocator) void {
        self.host.deinit(gpa);
        self.store.deinit();
    }
};

fn maxCorrPartBytes(m: *const graph.Modules, cw: ?*const CorrWeights) usize {
    const w = cw orelse return 16;
    const max_n: usize = corr.max_drafts;
    const max_tok: usize = 2 + (max_n - 2) * corr.pool_size;
    const max_key: usize = (max_n - 1) * corr.pool_size;
    var most: usize = 16;
    const specs = [_]struct { p: weights.Proj, rows: usize }{
        .{ .p = w.context_w, .rows = max_n - 1 },
        .{ .p = w.token_w, .rows = max_tok },
        .{ .p = w.gate_w, .rows = max_n - 1 },
        .{ .p = w.key_w, .rows = max_key },
    };
    for (specs) |sp| {
        const q = sp.p.bf16;
        for (1..sp.rows + 1) |r| most = @max(most, m.lane.partBytes(r, q));
    }
    return most;
}

/// Device and host scratch for LLaDA3 CUDA self-spec bidirectional preview + TVCE correction.
pub const SelfSpec = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    corr_w: ?CorrWeights,
    arena: cuda.DeviceBuffer,
    kp: u64, // bf16 [16, kda_stride]
    pos_end: u64, // i32 [1]
    shortlist_ids: u64, // u32 [15, 20]
    shortlist_lp: u64, // f32 [15, 20]
    gather_ids: u64, // i32 [282]
    gather_emb: u64, // bf16 [282, D]
    ctx_in: u64, // bf16 [14, D]
    tok_in: u64, // bf16 [262, D]
    key_in: u64, // bf16 [280, D]
    ctx_out: u64, // bf16 [14, 1536]
    tok_out: u64, // bf16 [262, 1536]
    gate_out: u64, // bf16 [14, 1024]
    key_out: u64, // bf16 [280, 1024]
    part: u64,
    host: HostScratch,

    pub fn hasWeights(w: *const weights.Weights) bool {
        const c = &w.config;
        if (!corr.admitsSelfSpecConfig(c.is_llada3, c.has_soldiff, c.llada3_block_size, c.llada3_mask_token, c.vocab)) return false;
        for (w.layers) |l| {
            if (l.mixer == .kda and l.mixer.kda.conv_right == 0) return false;
        }
        return true;
    }

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        stream: cuda.Stream,
        m: *const graph.Modules,
        pack: *const cuda.modelopt.Packer,
        ck: *core.Checkpoint,
        w: *const weights.Weights,
    ) !*SelfSpec {
        if (!hasWeights(w)) return error.NoDraftHead;
        const ss = try gpa.create(SelfSpec);
        errdefer gpa.destroy(ss);
        const c = &w.config;
        const D: usize = c.hidden;
        const max_n: usize = corr.max_drafts;
        const max_gather: usize = 2 + (max_n - 1) * corr.pool_size;
        const max_tok: usize = 2 + (max_n - 2) * corr.pool_size;
        const max_key: usize = (max_n - 1) * corr.pool_size;
        const kda_stride: usize = state.kdaStride(w);

        var cw = try CorrWeights.load(gpa, d, stream, pack, ck, c);
        errdefer if (cw) |*x| x.deinit(gpa);
        const part_bytes = maxCorrPartBytes(m, if (cw) |*x| x else null);

        const sizes = [_]usize{
            state.window_rows * kda_stride * 2, // kp
            16, // pos_end
            max_n * corr.pool_size * 4, // shortlist_ids
            max_n * corr.pool_size * 4, // shortlist_lp
            max_gather * 4, // gather_ids
            max_gather * D * 2, // gather_emb
            (max_n - 1) * D * 2, // ctx_in
            max_tok * D * 2, // tok_in
            max_key * D * 2, // key_in
            (max_n - 1) * 3 * corr.gru_hidden * 2, // ctx_out
            max_tok * 3 * corr.gru_hidden * 2, // tok_out
            (max_n - 1) * corr.key_dim * 2, // gate_out
            max_key * corr.key_dim * 2, // key_out
            part_bytes, // part
        };
        var total: usize = 0;
        for (sizes) |sz| total += align256(sz);
        var arena = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
        errdefer arena.free();
        try arena.fill8(0, null);
        var ptrs: [sizes.len]u64 = undefined;
        var off: usize = 0;
        for (sizes, &ptrs) |sz, *p| {
            p.* = arena.ptr + off;
            off += align256(sz);
        }

        const host = try HostScratch.init(gpa, D);
        ss.* = .{
            .gpa = gpa,
            .d = d,
            .corr_w = cw,
            .arena = arena,
            .kp = ptrs[0],
            .pos_end = ptrs[1],
            .shortlist_ids = ptrs[2],
            .shortlist_lp = ptrs[3],
            .gather_ids = ptrs[4],
            .gather_emb = ptrs[5],
            .ctx_in = ptrs[6],
            .tok_in = ptrs[7],
            .key_in = ptrs[8],
            .ctx_out = ptrs[9],
            .tok_out = ptrs[10],
            .gate_out = ptrs[11],
            .key_out = ptrs[12],
            .part = ptrs[13],
            .host = host,
        };
        return ss;
    }

    pub fn deinit(ss: *SelfSpec) void {
        const a = ss.gpa;
        ss.host.deinit(a);
        ss.arena.free();
        if (ss.corr_w) |*cw| cw.deinit(a);
        a.destroy(ss);
    }

    fn copyHtoD(ss: *const SelfSpec, s: cuda.Stream, dst: u64, src: []const u8) !void {
        try ss.d.check(ss.d.api.cuMemcpyHtoDAsync_v2(dst, src.ptr, src.len, s.handle), "cuMemcpyHtoDAsync");
    }

    fn copyDtoH(ss: *const SelfSpec, s: cuda.Stream, dst: []u8, src: u64) !void {
        try ss.d.check(ss.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, s.handle), "cuMemcpyDtoHAsync");
    }

    fn blockKdaBidir(ss: *const SelfSpec, o: Ops, b: *const state.Buffers, st: *const state.State, a: weights.Kda, c: *const Config, li: usize, rows: usize) !void {
        const D: usize = c.hidden;
        const H: usize = c.kda_heads;
        const n = H * graph.kda.dk;
        const ps = st.stride;
        if (a.qkv) |qkv| {
            try o.mm(qkv, b.normed, D, rows, b.tmp);
            try o.copy(b.tmp, 3 * n * 2, ss.kp, ps * 2, rows, 3 * n * 2);
            try o.mm(a.b, b.normed, D, rows, b.tmp);
            const bn = a.b.outputs();
            try o.copy(b.tmp, bn * 2, ss.kp + 3 * n * 2, ps * 2, rows, bn * 2);
        } else for ([_]weights.Proj{ a.q, a.k, a.v, a.b }, [_]usize{ 0, n, 2 * n, 3 * n }) |w, col0| {
            try o.mm(w, b.normed, D, rows, b.tmp);
            const w_n = w.outputs();
            try o.copy(b.tmp, w_n * 2, ss.kp + col0 * 2, ps * 2, rows, w_n * 2);
        }
        const fg_fused = a.fg != null;
        if (a.fg) |fg| {
            try o.mm(fg, b.normed, D, rows, b.ka);
        } else {
            try o.mm(a.f, b.normed, D, rows, b.ka);
            try o.mm(a.g, b.normed, D, rows, b.kg);
        }
        const fg_stride = if (fg_fused) 2 * n else n;
        const g_ptr = if (fg_fused) b.ka + n * 2 else b.kg;
        const cur = st.cur[li];
        try o.bikda(H, ss.kp, ps, 3 * n, b.ka, fg_stride, g_ptr, fg_stride, st.convAt(li), a.conv, a.conv_right, st.recAt(cur, li), a.a_log, a.dt_bias, a.o_norm, c.eps, c.lower_bound, rows, b.saves.out);
        try o.mm(a.o, b.saves.out, n, rows, b.y);
    }

    fn blockMlaBidir(ss: *const SelfSpec, o: Ops, b: *const state.Buffers, st: *const state.State, a: weights.Mla, ab: graph.Absorb, g: *const graph.Graph, mi: usize, rows: usize) !void {
        const c = &g.w.config;
        const D: usize = c.hidden;
        const H: usize = c.mla_heads;
        const qk: usize = c.qkDim();
        const nope: usize = c.nope;
        const dv: usize = c.v_dim;
        if (c.kv_lora != lw or nope != 128 or dv != 128 or c.rope_dim != ops.rope_width) return error.LatentShape;
        try block_mla.room(b, st, rows);
        if (a.q_a) |qa| {
            const ql: usize = c.q_lora;
            try o.mm(qa, b.normed, D, rows, b.qa_in);
            try glue.rmsnorm(o.set(), o.s, b.qa_in, ql, a.q_a_norm, b.qr, ql, null, c.eps, rows, ql);
            try o.mm(a.q_b.?, b.qr, ql, rows, b.q);
        } else try o.mm(a.q.?, b.normed, D, rows, b.q);
        const kvs = a.kv_a.outputs();
        try o.mm(a.kv_a, b.normed, D, rows, b.kv);
        try glue.rmsnorm(o.set(), o.s, b.kv, kvs, a.kv_a_norm, b.lat, kw, null, c.eps, rows, lw);
        if (a.gate) |gp| try o.mm(gp, b.normed, D, rows, b.g);
        try ops.absorbQ(&o.m.ling, o.s, b.q, qk, ab.wk, b.qa, kw, rows, H, nope, lw);

        const hw_n: u32 = c.mrope_section[1] + c.mrope_section[2];
        const use_mrope = st.mrope_pos3 != 0 and st.pos < st.mrope_frame_end;
        const shift: i32 = @as(i32, @intCast(st.rope_base)) + st.mrope_delta;
        var rp = st.pos_dev;
        if (!use_mrope and shift != 0) {
            try o.addI32Signed(st.pos_dev, shift, b.at + 4);
            rp = b.at + 4;
        }
        const qr: ops.RopeRows = .{ .x = b.q + nope * 2, .x_row = H * qk, .x_head = qk, .out = b.qa + lw * 2, .o_row = H * kw, .o_head = kw };
        const kr: ops.RopeRows = .{ .x = b.kv + lw * 2, .x_row = kvs, .x_head = 0, .out = b.lat + lw * 2, .o_row = kw, .o_head = 0 };
        if (use_mrope) {
            try o.mrope(qr, rows, H, st.pos_dev, st.mrope_pos3, st.mrope_frame_end, st.mrope_delta, hw_n, g.freq);
            try o.mrope(kr, rows, 1, st.pos_dev, st.mrope_pos3, st.mrope_frame_end, st.mrope_delta, hw_n, g.freq);
        } else {
            try ops.rope(&o.m.ling, o.s, qr, rows, H, rp, g.freq, 1);
            try ops.rope(&o.m.ling, o.s, kr, rows, 1, rp, g.freq, 1);
        }
        try latent.latentWrite(o.set(), o.s, b.lat, kw, st.cacheAt(mi), .{}, st.pos_dev, rows, kw);

        // Bidirectional intra-block attention: each row attends to [0 .. pos + rows - 1].
        try o.addI32(st.pos_dev, rows - 1, ss.pos_end);
        const nch = latent.chunksFor(st.pos + rows);
        const scale = c.smScale();
        for (0..rows) |r| {
            try ops.attention(&o.m.ling, o.set(), o.s, b.qa + r * H * kw * 2, st.cacheAt(mi), ss.pos_end, b.partials, b.ol + r * H * lw * 2, b.dummy, 1, H, lw, nch, scale);
        }
        try ops.expandV(&o.m.ling, o.s, b.ol, ab.wv, b.vn, rows, H, dv, lw);
        if (a.gate != null) try o.gate(b.vn, b.g, H, rows, H, dv);
        try o.mm(a.o, b.vn, H * dv, rows, b.y);
    }

    /// Run read-only bidirectional preview + TVCE CorrectionHead and write `out_drafts[0..depth]`.
    pub fn draft(ss: *SelfSpec, f: forward.Forward, st: *const state.State, anchor: u32, depth: usize, out_drafts: []u32) !void {
        const g = f.g;
        const c = &g.w.config;
        const max_block: usize = @min(@as(usize, c.llada3_block_size), state.window_rows);
        const mask_tok: u32 = c.llada3_mask_token orelse return error.NoDraftHead;
        if (max_block < 2 or depth == 0 or depth > out_drafts.len) return error.NoDraftHead;
        if (!corr.validShortlistVocab(c.vocab)) return error.BadVocabMask;
        if (anchor >= c.vocab or mask_tok >= c.vocab) return error.BadToken;

        const plan = corr.planDraft(max_block, depth, ss.corr_w != null) catch return error.NoDraftHead;
        const block = plan.block;
        const n_mask = plan.n_mask;
        const want = plan.want;
        if (st.pos + block > st.capacity) return error.CacheFull;

        // 1. Read-only bidirectional forward over [anchor, MASK x n_mask].
        var ids_buf: [state.window_rows]i32 = undefined;
        ids_buf[0] = @intCast(anchor);
        for (1..block) |r| ids_buf[r] = @intCast(mask_tok);
        try f.embed(ids_buf[0..block]);

        const o = f.ops();
        const b = f.b;
        const D: usize = c.hidden;
        for (g.w.layers, 0..) |l, j| {
            try o.rmsnorm(b.x, D, l.attn_norm, b.normed, D, c.eps, block, D);
            switch (l.mixer) {
                .kda => |a| try ss.blockKdaBidir(o, b, st, a, c, g.slot[j], block),
                .mla => |a| try ss.blockMlaBidir(o, b, st, a, g.absorb[g.slot[j]], g, g.slot[j], block),
            }
            try f.reduceAdd(block);
            try o.rmsnorm(b.x, D, l.mlp_norm, b.normed, D, c.eps, block, D);
            switch (l.ffn) {
                .dense => |m| try block_ffn.mlp(o, b, m, b.normed, D, block, 0, b.y),
                .moe => |e| try block_ffn.moe(o, b, e, g, l.index, block, null),
            }
            try f.reduceAdd(block);
        }

        // 2. Final norm, lm_head (+ vocab mask) on rows 1..block, and top-20 shortlist.
        try f.final(block);
        try f.logitsOf(1, n_mask);
        try o.llada3Shortlist(b.logits, ss.shortlist_ids, ss.shortlist_lp, n_mask, c.vocab);

        const sl_n = n_mask * corr.pool_size;
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.sl_ids[0..sl_n]), ss.shortlist_ids);
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.sl_lp[0..sl_n]), ss.shortlist_lp);
        if (!plan.use_corr) {
            try f.s.synchronize();
            for (0..want) |i| out_drafts[i] = ss.host.sl_ids[i * corr.pool_size];
            return;
        }
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.hidden[0 .. n_mask * D]), b.normed + D * 2);
        try f.s.synchronize();

        // 3. Gather needed embeddings on GPU (2 + (n_mask - 1) * 20 rows), prepare inputs, run 4 GEMMs.
        const cw = &ss.corr_w.?;
        const first_tok = ss.host.sl_ids[0];
        const n_gather: usize = 2 + (n_mask - 1) * corr.pool_size;
        const n_tok: usize = plan.n_tok;
        const n_key: usize = plan.n_key;
        var g_ids: [2 + (corr.max_drafts - 1) * corr.pool_size]i32 = undefined;
        g_ids[0] = @intCast(anchor);
        g_ids[1] = @intCast(first_tok);
        for (1..n_mask) |si| {
            for (0..corr.pool_size) |m_i| {
                g_ids[2 + (si - 1) * corr.pool_size + m_i] = @intCast(ss.host.sl_ids[si * corr.pool_size + m_i]);
            }
        }
        try ss.copyHtoD(f.s, ss.gather_ids, std.mem.sliceAsBytes(g_ids[0..n_gather]));
        try glue.embedB16(o.set(), f.s, ss.gather_ids, g.w.embed, ss.gather_emb, n_gather, D, 1);
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.emb[0 .. n_gather * D]), ss.gather_emb);
        try f.s.synchronize();

        corr.prepareGathered(
            D,
            n_mask,
            ss.host.hidden[0 .. n_mask * D],
            ss.host.emb[0 .. n_gather * D],
            ss.host.ctx_in[0 .. (n_mask - 1) * D],
            ss.host.tok_in[0 .. n_tok * D],
            ss.host.tok_norms[0..n_tok],
            ss.host.key_in[0 .. n_key * D],
        );
        try ss.copyHtoD(f.s, ss.ctx_in, std.mem.sliceAsBytes(ss.host.ctx_in[0 .. (n_mask - 1) * D]));
        try ss.copyHtoD(f.s, ss.tok_in, std.mem.sliceAsBytes(ss.host.tok_in[0 .. n_tok * D]));
        try ss.copyHtoD(f.s, ss.key_in, std.mem.sliceAsBytes(ss.host.key_in[0 .. n_key * D]));

        var co = o;
        co.prompt = false;
        co.part = ss.part;
        try co.mm(cw.context_w, ss.ctx_in, D, n_mask - 1, ss.ctx_out);
        try co.mm(cw.token_w, ss.tok_in, D, n_tok, ss.tok_out);
        try co.mm(cw.gate_w, b.normed + 2 * D * 2, D, n_mask - 1, ss.gate_out);
        try co.mm(cw.key_w, ss.key_in, D, n_key, ss.key_out);

        const ctx_n = (n_mask - 1) * 3 * corr.gru_hidden;
        const tok_n = n_tok * 3 * corr.gru_hidden;
        const gate_n = (n_mask - 1) * corr.key_dim;
        const key_n = n_key * corr.key_dim;
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.ctx_bf[0..ctx_n]), ss.ctx_out);
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.tok_bf[0..tok_n]), ss.tok_out);
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.gate_bf[0..gate_n]), ss.gate_out);
        try ss.copyDtoH(f.s, std.mem.sliceAsBytes(ss.host.key_bf[0..key_n]), ss.key_out);
        try f.s.synchronize();

        for (ss.host.ctx_bf[0..ctx_n], ss.host.ctx_f32[0..ctx_n]) |hv, *fv| fv.* = corr.bf16ToF32(hv);
        for (ss.host.tok_bf[0..tok_n], ss.host.tok_f32[0..tok_n]) |hv, *fv| fv.* = corr.bf16ToF32(hv);
        for (ss.host.gate_bf[0..gate_n], ss.host.gate_f32[0..gate_n]) |hv, *fv| fv.* = corr.bf16ToF32(hv);

        var drafted: [corr.max_drafts]u32 = undefined;
        const inp: corr.RoundInputs = .{
            .n = n_mask,
            .anchor = anchor,
            .first_token = first_tok,
            .ids = ss.host.sl_ids[0..sl_n],
            .lp = ss.host.sl_lp[0..sl_n],
            .hidden_bf16 = ss.host.hidden[0 .. n_mask * D],
            .tok_inputs = ss.host.tok_f32[0..tok_n],
            .tok_norms = ss.host.tok_norms[0..n_tok],
            .context = ss.host.ctx_f32[0..ctx_n],
            .gate_raw = ss.host.gate_f32[0..gate_n],
            .keys_bf16 = ss.host.key_bf[0..key_n],
        };
        try corr.draftGreedy(&cw.host, &inp, drafted[0..n_mask]);
        @memcpy(out_drafts[0..want], drafted[0..want]);
    }
};
