//! LLaDA3.0 native Self-Spec Block Diffusion drafter (BiKDA + bidirectional MLA + TVCE CorrectionHead).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const Config = @import("config.zig").Config;
const kernels = @import("native_kernels.zig");
const io_mod = @import("native_graph_io.zig");
const corr = @import("llada3_correction.zig");
const round = @import("native_round.zig");
const backend_mod = @import("native_backend.zig");

const Metal = backend_mod.Metal;
const Reader = io_mod.Reader;
const Linear = io_mod.Linear;
const Ref = kernels.Ref;

pub const CorrWeights = struct {
    token_w: Linear, // [3 * 512, D]
    context_w: Linear, // [3 * 512, D]
    gate_w: Linear, // [1024, D]
    key_w: Linear, // [1024, D]
    host: corr.HostWeights,

    pub fn deinit(self: *CorrWeights, gpa: std.mem.Allocator) void {
        self.host.deinit(gpa);
    }
};

fn readF32Slice(gpa: std.mem.Allocator, r: *Reader, name: []const u8, expected: usize) ![]f32 {
    const sl = try r.get(name);
    if (sl.entry.dtype != .f32 or sl.bytes.len != expected * 4) return error.BadTensorShape;
    const out = try gpa.alloc(f32, expected);
    @memcpy(std.mem.sliceAsBytes(out), sl.bytes);
    return out;
}

fn uploadF32MatrixAsLinear(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    src_f32: []const f32,
    rows: u32,
    cols: u32,
    row_stride: usize,
    col_off: usize,
) !Linear {
    const count = @as(usize, rows) * cols;
    const opts = io_mod.opts;
    if (k.bf16_nax != null) {
        const dst = try io_mod.allocBuf(owned, gpa, device, count * 2);
        const dst16 = dst.slice(u16, count);
        for (0..rows) |r| {
            const s = src_f32[r * row_stride + col_off ..][0..cols];
            const d = dst16[r * cols ..][0..cols];
            for (s, d) |v, *out| out.* = corr.f32ToBf16(v);
        }
        return .{ .bf16 = dst };
    }
    const stage = try device.buffer(count * 2, opts);
    defer stage.deinit();
    const st16 = stage.slice(u16, count);
    for (0..rows) |r| {
        const s = src_f32[r * row_stride + col_off ..][0..cols];
        const d = st16[r * cols ..][0..cols];
        for (s, d) |v, *out| out.* = corr.f32ToBf16(v);
    }
    const dst = try io_mod.allocBuf(owned, gpa, device, count * 2);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    k.interleaved(e, .{ .buf = stage }, .{ .buf = dst }, rows, cols);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return .{ .bf16 = dst };
}

/// Load `correction_head.*` weights from checkpoint if present (55.6 MiB F32 -> ~25 MiB BF16 GPU + ~9 MiB host).
pub fn loadCorrWeights(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    r: *Reader,
    c: *const Config,
) !?CorrWeights {
    if (!c.has_correction_head or !r.contains("correction_head.gru.weight_ih_l0")) return null;
    const D: usize = c.hidden;
    const gh: usize = corr.gru_hidden;
    const kd: usize = corr.key_dim;

    const ih = try readF32Slice(gpa, r, "correction_head.gru.weight_ih_l0", 3 * gh * 2 * D);
    defer gpa.free(ih);
    const gate_f = try readF32Slice(gpa, r, "correction_head.gate.weight", kd * D);
    defer gpa.free(gate_f);
    const key_f = try readF32Slice(gpa, r, "correction_head.key.weight", kd * D);
    defer gpa.free(key_f);

    const token_w = try uploadF32MatrixAsLinear(owned, gpa, device, queue, k, ih, @intCast(3 * gh), @intCast(D), 2 * D, 0);
    const context_w = try uploadF32MatrixAsLinear(owned, gpa, device, queue, k, ih, @intCast(3 * gh), @intCast(D), 2 * D, D);
    const gate_w = try uploadF32MatrixAsLinear(owned, gpa, device, queue, k, gate_f, @intCast(kd), @intCast(D), D, 0);
    const key_w = try uploadF32MatrixAsLinear(owned, gpa, device, queue, k, key_f, @intCast(kd), @intCast(D), D, 0);

    const weight_hh = try readF32Slice(gpa, r, "correction_head.gru.weight_hh_l0", 3 * gh * gh);
    errdefer gpa.free(weight_hh);
    const proj_raw = try readF32Slice(gpa, r, "correction_head.proj.weight", kd * gh);
    errdefer gpa.free(proj_raw);
    for (proj_raw) |*v| v.* = corr.roundBf16(v.*);
    const gate_bias = try readF32Slice(gpa, r, "correction_head.gate.bias", kd);
    errdefer gpa.free(gate_bias);
    for (gate_bias) |*v| v.* = corr.roundBf16(v.*);

    const s0w_sl = try readF32Slice(gpa, r, "correction_head.strength.0.weight", corr.strength_hidden * 4);
    defer gpa.free(s0w_sl);
    const s0b_sl = try readF32Slice(gpa, r, "correction_head.strength.0.bias", corr.strength_hidden);
    defer gpa.free(s0b_sl);
    const s2w_sl = try readF32Slice(gpa, r, "correction_head.strength.2.weight", corr.strength_hidden);
    defer gpa.free(s2w_sl);
    const s2b_sl = try readF32Slice(gpa, r, "correction_head.strength.2.bias", 1);
    defer gpa.free(s2b_sl);

    var host: corr.HostWeights = .{
        .width = D,
        .weight_hh = weight_hh,
        .proj_bf16 = proj_raw,
        .gate_bias = gate_bias,
        .strength0_w = undefined,
        .strength0_b = undefined,
        .strength2_w = undefined,
        .strength2_b = s2b_sl[0],
        .has_learned_power = false,
    };
    @memcpy(&host.strength0_w, s0w_sl);
    @memcpy(&host.strength0_b, s0b_sl);
    @memcpy(&host.strength2_w, s2w_sl);

    if (r.contains("correction_head.scale_weight") and r.contains("correction_head.preview")) {
        const sw_sl = try readF32Slice(gpa, r, "correction_head.scale_weight", corr.strength_hidden);
        defer gpa.free(sw_sl);
        const pv_sl = try readF32Slice(gpa, r, "correction_head.preview", D);
        @memcpy(&host.scale_weight, sw_sl);
        host.preview = pv_sl;
        host.has_learned_power = true;
    }

    std.log.info("ling: loaded LLaDA3 TVCE correction_head (width={d}, learned_power={})", .{ D, host.has_learned_power });
    return .{ .token_w = token_w, .context_w = context_w, .gate_w = gate_w, .key_w = key_w, .host = host };
}

pub fn admitsConfig(c: *const Config) bool {
    return corr.admitsSelfSpecConfig(c.is_llada3, c.has_soldiff, c.llada3_block_size, c.llada3_mask_token, c.vocab);
}

/// Per-backend scratch buffers for LLaDA3 self-spec preview + TVCE correction (~14 MiB).
pub const SelfSpec = struct {
    a: std.mem.Allocator,
    shortlist_ids: mtl.Buffer, // [15, 20] u32
    shortlist_lp: mtl.Buffer, // [15, 20] f32
    ctx_in: mtl.Buffer, // [14, D] bf16
    tok_in: mtl.Buffer, // [262, D] bf16
    key_in: mtl.Buffer, // [280, D] bf16
    ctx_out: mtl.Buffer, // [14, 1536] f32
    tok_out: mtl.Buffer, // [262, 1536] f32
    gate_out: mtl.Buffer, // [14, 1024] f32
    key_out: mtl.Buffer, // [280, 1024] bf16
    tok_norms: []f32, // [262] f32

    pub fn init(a: std.mem.Allocator, device: mtl.Device, c: *const Config) !*SelfSpec {
        if (!admitsConfig(c)) return error.LingNoDraftHead;
        const s = try a.create(SelfSpec);
        errdefer a.destroy(s);
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const D: usize = c.hidden;
        const max_n: usize = corr.max_drafts;
        const max_tok: usize = 2 + (max_n - 2) * corr.pool_size;
        const max_key: usize = (max_n - 1) * corr.pool_size;

        s.a = a;
        s.shortlist_ids = try device.buffer(max_n * corr.pool_size * 4, opts);
        errdefer s.shortlist_ids.deinit();
        s.shortlist_lp = try device.buffer(max_n * corr.pool_size * 4, opts);
        errdefer s.shortlist_lp.deinit();
        s.ctx_in = try device.buffer((max_n - 1) * D * 2, opts);
        errdefer s.ctx_in.deinit();
        s.tok_in = try device.buffer(max_tok * D * 2, opts);
        errdefer s.tok_in.deinit();
        s.key_in = try device.buffer(max_key * D * 2, opts);
        errdefer s.key_in.deinit();
        s.ctx_out = try device.buffer((max_n - 1) * 3 * corr.gru_hidden * 4, opts);
        errdefer s.ctx_out.deinit();
        s.tok_out = try device.buffer(max_tok * 3 * corr.gru_hidden * 4, opts);
        errdefer s.tok_out.deinit();
        s.gate_out = try device.buffer((max_n - 1) * corr.key_dim * 4, opts);
        errdefer s.gate_out.deinit();
        s.key_out = try device.buffer(max_key * corr.key_dim * 2, opts);
        errdefer s.key_out.deinit();
        s.tok_norms = try a.alloc(f32, max_tok);
        return s;
    }

    pub fn buffers(self: *const SelfSpec, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        inline for (.{
            self.shortlist_ids, self.shortlist_lp, self.ctx_in,  self.tok_in,
            self.key_in,        self.ctx_out,      self.tok_out, self.gate_out,
            self.key_out,
        }) |b| try out.append(gpa, b);
    }

    pub fn deinit(self: *SelfSpec) void {
        self.a.free(self.tok_norms);
        self.key_out.deinit();
        self.gate_out.deinit();
        self.tok_out.deinit();
        self.ctx_out.deinit();
        self.key_in.deinit();
        self.tok_in.deinit();
        self.ctx_in.deinit();
        self.shortlist_lp.deinit();
        self.shortlist_ids.deinit();
        self.a.destroy(self);
    }
};

pub const prior = [_]f64{ 0.88, 0.84, 0.82, 0.80, 0.78, 0.76, 0.75, 0.74, 0.73, 0.72, 0.71, 0.70, 0.69, 0.68, 0.67 };

/// Run read-only bidirectional preview + TVCE CorrectionHead for each requested stream.
pub fn draft(m: *Metal, requests: []const be.DraftRequest, readFn: *const fn (*Metal, u64) anyerror!u32) !void {
    const ss = m.self_spec orelse return error.LingNoDraftHead;
    if (requests.len == 0) return;
    if (!m.healthy.load(.acquire)) return error.LingEngineFailed;

    const c = &m.graph.c;
    const max_block: u32 = @min(c.llada3_block_size, backend_mod.window);
    const mask_tok: u32 = c.llada3_mask_token orelse return error.LingNoDraftHead;
    if (!admitsConfig(c) or max_block < 2) return error.LingNoDraftHead;
    const H: usize = c.hidden;

    for (requests) |req| {
        const slot = try m.find(req.stream);
        if (req.lanes != null or req.early) return error.LingTreeUnsupported;
        const plan = corr.planDraft(max_block, req.depth, m.graph.llada3_corr != null) catch return error.LingNoDraftHead;
        const block: u32 = @intCast(plan.block);
        const n_mask: u32 = @intCast(plan.n_mask);
        const req_depth: u32 = @intCast(plan.want);
        if (req_depth == 0) {
            m.slots[slot].held_count = 0;
            continue;
        }
        const anchor: u32 = if (req.follow.len > 0)
            req.follow[req.follow.len - 1]
        else if (req.first) |fd| switch (fd) {
            .value => |v| v,
            .handle => |h| try readFn(m, h),
        } else return error.LingWindow;
        if (anchor >= c.vocab) return error.LingTokenOutOfRange;

        const st = &m.state.streams[slot];
        if (st.pos + block > m.state.limits.max_ctx) {
            m.slots[slot].held_count = 0;
            continue;
        }

        // 1. Build [anchor, MASK, MASK, ..., MASK] (block rows) and write KDA seg + MLA write/attend rows.
        const ids_buf = m.scratch.ids.slice(u32, block);
        ids_buf[0] = anchor;
        for (1..block) |r| ids_buf[r] = mask_tok;

        const kseg = m.scratch.kseg.slice(kernels.KdaSeg, 1);
        kseg[0] = .{ .first = 0, .rows = block, .kept = st.kept, .flags = 0, .slot = slot };

        var slots_arr: [backend_mod.window]u32 = undefined;
        var pos_arr: [backend_mod.window]u32 = undefined;
        for (0..block) |r| {
            slots_arr[r] = slot;
            pos_arr[r] = st.pos + @as(u32, @intCast(r));
        }
        var vis_arr: [8]round.SlotVision = undefined;
        try m.scratch.writeMlaRowsWithVision(&m.state, 0, slots_arr[0..block], pos_arr[0..block], m.slotVisions(&vis_arr));

        const mr_att = m.scratch.mrows_attend.slice(kernels.MlaRow, block);
        const end_pos: u32 = st.pos + block - 1;
        for (0..block) |r| mr_att[r] = .{ .slot = slot, .pos = end_pos };

        m.scratch.rows = block;
        m.scratch.nseg = 1;
        m.scratch.min_pos = st.pos;
        m.scratch.max_pos = end_pos;
        m.scratch.kda_fast_prefill = false;

        // 2. CB 1: Read-only 42-layer bidirectional preview + lm_head + vocab mask + top-20 shortlist.
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = m.queue.commandBuffer();
            try round.encodeBidirectionalPreview(
                m.k,
                m.graph,
                &m.scratch,
                &m.state,
                cb,
                .{ .buf = ss.shortlist_ids },
                .{ .buf = ss.shortlist_lp },
            );
            cb.commit();
            cb.wait();
            if (cb.failure() != null) {
                m.healthy.store(false, .release);
                return error.LingGpuFailed;
            }
        }

        const sl_ids = ss.shortlist_ids.slice(u32, @as(usize, n_mask) * corr.pool_size);
        const sl_lp = ss.shortlist_lp.slice(f32, @as(usize, n_mask) * corr.pool_size);
        const held_dst = &m.slots[slot].held;

        // 3. Apply TVCE CorrectionHead when n_mask >= 2 and weights exist, else shortlist argmax.
        if (plan.use_corr) {
            const cw = &m.graph.llada3_corr.?;
            const n: usize = plan.n_mask;
            const n_tok: usize = plan.n_tok;
            const n_key: usize = plan.n_key;
            const hidden_all = m.scratch.xin.slice(u16, @as(usize, block) * H);
            const hidden_mask = hidden_all[H..][0 .. n * H];
            const embed_all = m.graph.embed.slice(u16, @as(usize, c.vocab) * H);
            const first_tok = sl_ids[0];

            try corr.prepareGemmInputs(
                H,
                c.vocab,
                n,
                anchor,
                first_tok,
                sl_ids,
                hidden_mask,
                embed_all,
                ss.ctx_in.slice(u16, (n - 1) * H),
                ss.tok_in.slice(u16, n_tok * H),
                ss.tok_norms[0..n_tok],
                ss.key_in.slice(u16, n_key * H),
            );

            // CB 2: 4 batched GPU GEMMs for CorrectionHead (context, token_inputs, gate_raw, keys).
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = m.queue.commandBuffer();
                const e = cb.compute(.concurrent);
                const D32: u32 = @intCast(H);
                const gh3: u32 = @intCast(3 * corr.gru_hidden);
                const kd32: u32 = @intCast(corr.key_dim);
                round.linearProjRows(m.k, m.graph, &m.scratch, e, .{ .buf = ss.ctx_in }, cw.context_w, .{ .buf = ss.ctx_out }, @intCast(n - 1), D32, gh3, D32, gh3, true);
                round.linearProjRows(m.k, m.graph, &m.scratch, e, .{ .buf = ss.tok_in }, cw.token_w, .{ .buf = ss.tok_out }, @intCast(n_tok), D32, gh3, D32, gh3, true);
                round.linearProjRows(m.k, m.graph, &m.scratch, e, m.scratch.ref("xin").at(2 * H * 2), cw.gate_w, .{ .buf = ss.gate_out }, @intCast(n - 1), D32, kd32, D32, kd32, true);
                round.linearProjRows(m.k, m.graph, &m.scratch, e, .{ .buf = ss.key_in }, cw.key_w, .{ .buf = ss.key_out }, @intCast(n_key), D32, kd32, D32, kd32, false);
                e.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) {
                    m.healthy.store(false, .release);
                    return error.LingGpuFailed;
                }
            }

            var drafted: [corr.max_drafts]u32 = undefined;
            const inp: corr.RoundInputs = .{
                .n = n,
                .anchor = anchor,
                .first_token = first_tok,
                .ids = sl_ids,
                .lp = sl_lp,
                .hidden_bf16 = hidden_mask,
                .tok_inputs = ss.tok_out.slice(f32, n_tok * 3 * corr.gru_hidden),
                .tok_norms = ss.tok_norms[0..n_tok],
                .context = ss.ctx_out.slice(f32, (n - 1) * 3 * corr.gru_hidden),
                .gate_raw = ss.gate_out.slice(f32, (n - 1) * corr.key_dim),
                .keys_bf16 = ss.key_out.slice(u16, n_key * corr.key_dim),
            };
            try corr.draftGreedy(&cw.host, &inp, drafted[0..n]);
            @memcpy(held_dst[0..req_depth], drafted[0..req_depth]);
        } else {
            for (0..req_depth) |i| held_dst[i] = sl_ids[i * corr.pool_size];
        }
        m.slots[slot].held_count = req_depth;
    }
}
