//! Scratch buffers, vision spans, and YaRN/MRoPE angle generation for lossless Ling Metal rounds.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const Config = config.Config;
const kernels = @import("native_kernels.zig");
const tfq6_kernels = @import("native_kernels_tfq6.zig");
const tfq6 = @import("native_tfq6.zig");
const State = @import("native_state.zig").State;
const exl3_mod = @import("native_exl3.zig");
const fitq2_exec = @import("native_fitq2_exec.zig");
const graph_mod = @import("native_graph.zig");
const synth = @import("synth.zig");
const Ref = kernels.Ref;
pub const RoutedFormat = graph_mod.RoutedFormat;
pub const max_routed_pairs: u32 = 65535;

pub const Segment = struct { slot: u32, rows: u32, commit: bool };
pub const LogitsMode = enum { all, last, none, last_and_hidden, hidden_only };
pub const VisionSpan = struct { at: u32, n: u32, row: u32 };
pub const SampleSpan = struct { first: u32, count: u32 };

pub const SlotVision = struct {
    rows: ?mtl.Buffer = null,
    spans: []const VisionSpan = &.{},
    pos3: []const i32 = &.{},
    frame_end: u32 = 0,
    delta: i32 = 0,
};

pub const VisionCopy = struct {
    rows: mtl.Buffer,
    spans: []const VisionSpan,
    chunk_pos: u32,
};

pub const TapCapture = struct {
    layers: []const u32,
    dst: mtl.Buffer,
    pipe: mtl.Pipeline,
};

pub fn slotPos3(vis: SlotVision, mrope_delta: i32, seq_pos: u32) [3]i32 {
    if (vis.pos3.len > 0) {
        if (seq_pos < vis.frame_end) {
            const off = @as(usize, seq_pos) * 3;
            return .{ vis.pos3[off], vis.pos3[off + 1], vis.pos3[off + 2] };
        }
        const p = @as(i32, @intCast(seq_pos)) + vis.delta;
        return .{ p, p, p };
    }
    const p = @as(i32, @intCast(seq_pos)) + mrope_delta;
    return .{ p, p, p };
}

/// Write Ling-3.2/3.3 MRoPE angles for one row: [H+W interleaved (0..hw-1), T block (hw..half-1)].
pub fn writeRowAngles(ang: []f32, row_idx: u32, rope_dim: u32, mrope_section: [3]u32, inv_freqs: *const [64]f64, p3: [3]i32) void {
    const half_rope: usize = rope_dim / 2;
    const hw_n: usize = @as(usize, mrope_section[1]) + mrope_section[2];
    const base = @as(usize, row_idx) * rope_dim;
    for (0..half_rope) |i| {
        const axis: usize = if (hw_n > 0 and hw_n <= half_rope) (if (i < hw_n) (if ((i & 1) == 0) 1 else 2) else 0) else 0;
        const angle = @as(f64, @floatFromInt(p3[axis])) * inv_freqs[i];
        ang[base + i * 2] = @floatCast(@cos(angle));
        ang[base + i * 2 + 1] = @floatCast(@sin(angle));
    }
}

pub fn hasVisionOverlap(vc: VisionCopy, rows_n: u32) bool {
    const c_lo = vc.chunk_pos;
    const c_hi = c_lo + rows_n;
    for (vc.spans) |sp| {
        if (sp.at < c_hi and c_lo < sp.at + sp.n) return true;
    }
    return false;
}

pub fn blitVisionSpans(cb: mtl.CommandBuffer, vc: VisionCopy, dst: mtl.Buffer, rows_n: u32, hidden: u32) void {
    const c_lo = vc.chunk_pos;
    const c_hi = c_lo + rows_n;
    const row_bytes: usize = @as(usize, hidden) * 2;
    const blt = cb.blit();
    for (vc.spans) |sp| {
        const lo = @max(c_lo, sp.at);
        const hi = @min(c_hi, sp.at + sp.n);
        if (lo >= hi) continue;
        const src_row: usize = sp.row + (lo - sp.at);
        const dst_row: usize = lo - c_lo;
        blt.copy(vc.rows, src_row * row_bytes, dst, dst_row * row_bytes, @as(usize, hi - lo) * row_bytes);
    }
    blt.end();
}

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// Compute work_sc scratch byte size from backbone config and routed expert format.
pub fn workScratchBytes(c: *const Config, routed: RoutedFormat, rows_max: u32) usize {
    const R: usize = (@as(usize, rows_max) + 31) / 32 * 32;
    const H: usize = c.hidden;
    const W: usize = @as(usize, c.kda_heads) * c.kda_dim;
    const P = R * c.topk;

    const fp8_max_tiles = @min(P, @as(usize, c.experts) + P / 16);
    const fp8_moe_bytes = align16(fp8_max_tiles * @sizeOf(kernels.Fp8Tile)) + align16(P * 4) + 16 + align16(P * H * 2) + 256;
    const tfq6_moe_bytes = if (routed == .tfq6) tfq6_kernels.Scratch.bytes(R, c.topk, H, c.moe_inter) else 0;
    const exl3_moe_bytes = if (routed == .exl3) exl3_mod.scratchBytes(R, H, c.moe_inter, c.topk) else 0;
    const fitq2_moe_bytes = if (routed == .fitq2) fitq2_exec.scratchBytes(R, H, c.moe_inter, c.experts, c.topk) else 0;
    const kda_pf_bytes = align16(R * W * 4) * 5 + align16(R * c.kda_heads * 4) + 256;
    const kda_dec_bytes = align16(R * W * 4) * 3 + align16(R * 3 * W * 2) + align16(R * 9 * W * 2) + 256;
    const moe_bytes = @max(@max(fp8_moe_bytes, tfq6_moe_bytes), @max(exl3_moe_bytes, fitq2_moe_bytes));
    return @max(moe_bytes, @max(kda_pf_bytes, kda_dec_bytes));
}

/// Validate routed pair cap (<= 65,535 for EXL3/FITQ2) and return required work_sc bytes.
pub fn validateWorkScratch(c: *const Config, routed: RoutedFormat, rows_max: u32) error{RoundTooLarge}!usize {
    if (rows_max == 0) return error.RoundTooLarge;
    if ((routed == .exl3 or routed == .fitq2) and @as(u64, rows_max) * @as(u64, c.topk) > max_routed_pairs) {
        return error.RoundTooLarge;
    }
    return workScratchBytes(c, routed, rows_max);
}

pub const Scratch = struct {
    rows_max: u32,
    rows: u32 = 0,
    nseg: u32 = 0,
    min_pos: u32 = 0,
    max_pos: u32 = 0,
    csa_scores_floats: u32 = 0,
    work_bytes: usize = 0,
    kda_fast_prefill: bool = false,
    yarn_factor: f64 = 1.0,
    trained_ctx: u32 = 262144,
    ids: mtl.Buffer,
    kseg: mtl.Buffer,
    csa_segs: mtl.Buffer,
    mrows: mtl.Buffer,
    mrows_attend: mtl.Buffer,
    angles: mtl.Buffer,
    x: mtl.Buffer,
    xin: mtl.Buffer,
    delta: mtl.Buffer,
    rdma_local: mtl.Buffer,
    rdma_remote: mtl.Buffer,
    proj: mtl.Buffer,
    f: mtl.Buffer,
    braw: mtl.Buffer,
    g2: mtl.Buffer,
    y: mtl.Buffer,
    qa: mtl.Buffer,
    qan: mtl.Buffer,
    q: mtl.Buffer,
    kv: mtl.Buffer,
    mgate: mtl.Buffer,
    qlat: mtl.Buffer,
    partial: mtl.Buffer,
    olat: mtl.Buffer,
    csa_wk: mtl.Buffer,
    csa_wkg: mtl.Buffer,
    csa_q: mtl.Buffer,
    csa_w: mtl.Buffer,
    csa_scores: mtl.Buffer,
    csa_top_blocks: mtl.Buffer,
    csa_top_counts: mtl.Buffer,
    rlogits: mtl.Buffer,
    tids: mtl.Buffer,
    tw: mtl.Buffer,
    dgate: mtl.Buffer,
    dup: mtl.Buffer,
    dact: mtl.Buffer,
    sh: mtl.Buffer,
    bf16_act: mtl.Buffer,
    work_sc: mtl.Buffer,
    logits: mtl.Buffer,
    tokens: mtl.Buffer,
    sample_seeds: mtl.Buffer,
    sample_pos: mtl.Buffer,
    sample_cfg: mtl.Buffer,
    sample_kcap: mtl.Buffer,
    part: mtl.Buffer,
    rot: mtl.Buffer,

    /// What a TFQ6 pack adds: the rotation scratch for its widest step, and the routed experts' room in `work_sc`.
    pub const Tfq6Need = struct { widest: tfq6.Rotations.Step = .{}, routed: bool = false };

    pub fn init(device: mtl.Device, c: *const Config, rows_max: u32) !Scratch {
        return initOpts(device, c, graph_mod.defaultRoutedFormat(c.quant), rows_max, rows_max, rows_max, true, .{});
    }

    pub fn initOpts(device: mtl.Device, c: *const Config, routed: RoutedFormat, rows_max: u32, logits_rows: u32, partial_rows: u32, need_part: bool, tfq6_need: Tfq6Need) !Scratch {
        const R: usize = (@as(usize, rows_max) + 31) / 32 * 32;
        const tfq6_work = if (tfq6_need.routed) tfq6_kernels.Scratch.bytes(R, c.topk, c.hidden, c.moe_inter) else 0;
        const work_bytes = @max(try validateWorkScratch(c, routed, rows_max), tfq6_work);
        const LR: usize = @max(@as(usize, logits_rows), 1);
        const PR: usize = @max(@as(usize, partial_rows), 1);
        const H: usize = c.hidden;
        const W: usize = @as(usize, c.kda_heads) * c.kda_dim;
        const P = R * c.topk;
        const heads: usize = c.mla_heads;
        const max_inter: usize = @max(c.dense_inter, c.shared_inter);

        const has_csa = c.hasCsaIndexer();
        const idx_h: usize = if (has_csa) c.index_n_heads else 0;
        const idx_d: usize = if (has_csa) c.index_head_dim else 0;
        const budget: usize = if (has_csa) c.indexBudget() else 0;
        const csa_scores_floats: u32 = if (has_csa) 33_554_432 else 0;

        var s: Scratch = undefined;
        s.rows_max = rows_max;
        s.rows = 0;
        s.nseg = 0;
        s.min_pos = 0;
        s.max_pos = 0;
        s.csa_scores_floats = csa_scores_floats;
        s.work_bytes = work_bytes;
        s.kda_fast_prefill = false;
        s.yarn_factor = 1.0;
        s.trained_ctx = c.max_position_embeddings;
        const sizes = .{
            .{ "ids", R * 4 },
            .{ "kseg", R * @sizeOf(kernels.KdaSeg) },
            .{ "csa_segs", if (has_csa) R * @sizeOf(kernels.CsaSeg) else 16 },
            .{ "mrows", R * @sizeOf(kernels.MlaRow) },
            .{ "mrows_attend", R * @sizeOf(kernels.MlaRow) },
            .{ "angles", R * c.rope_dim * 4 },
            .{ "x", R * H * 2 },
            .{ "xin", R * H * 2 },
            .{ "delta", R * H * 2 },
            .{ "rdma_local", if (routed == .fp8) R * H * 4 else 16 },
            .{ "rdma_remote", if (routed == .fp8) R * H * 4 else 16 },
            .{ "proj", R * 3 * W * 2 },
            .{ "f", R * W * 2 },
            .{ "braw", R * c.kda_heads * 2 },
            .{ "g2", R * @max(W, heads * c.v_dim) * 2 },
            .{ "y", R * @max(W, heads * c.v_dim) * 2 },
            .{ "qa", R * @max(c.q_lora, 16) * 2 },
            .{ "qan", R * @max(c.q_lora, 16) * 2 },
            .{ "q", R * heads * c.qkDim() * 2 },
            .{ "kv", R * (c.kv_lora + c.rope_dim) * 2 },
            .{ "mgate", R * heads * 2 },
            .{ "qlat", R * heads * c.kv_lora * 4 },
            .{ "partial", PR * kernels.mla_splits * heads * (c.kv_lora + 2) * 4 },
            .{ "olat", R * heads * c.kv_lora * 4 },
            .{ "csa_wk", if (has_csa) R * idx_d * 2 else 16 },
            .{ "csa_wkg", if (has_csa) R * idx_d * 2 else 16 },
            .{ "csa_q", if (has_csa) R * idx_h * idx_d * 2 else 16 },
            .{ "csa_w", if (has_csa) R * idx_h * 2 else 16 },
            .{ "csa_scores", if (has_csa) @as(usize, csa_scores_floats) * 4 else 16 },
            .{ "csa_top_blocks", if (has_csa) R * budget * 4 else 16 },
            .{ "csa_top_counts", if (has_csa) R * 4 else 16 },
            .{ "rlogits", R * c.experts * 4 },
            .{ "tids", P * 4 },
            .{ "tw", P * 4 },
            .{ "dgate", R * @max(max_inter, 16) * 2 },
            .{ "dup", R * @max(max_inter, 16) * 2 },
            .{ "dact", R * @max(max_inter, 16) * 2 },
            .{ "sh", R * H * 2 },
            .{ "bf16_act", P * c.moe_inter * 2 },
            .{ "work_sc", work_bytes },
            .{ "logits", LR * c.vocab * 2 },
            .{ "tokens", LR * 4 },
            .{ "sample_seeds", LR * 2 * 4 },
            .{ "sample_pos", LR * 4 },
            .{ "sample_cfg", LR * 4 * 4 },
            .{ "sample_kcap", LR * 4 },
            .{ "part", if (need_part) kernels.partFloats(rows_max) * 4 else 16 },
            .{ "rot", tfq6.Rotations.scratchBytes(R, tfq6_need.widest) },
        };
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var made: [sizes.len]mtl.Buffer = undefined;
        var n: usize = 0;
        errdefer for (made[0..n]) |b| b.deinit();
        inline for (sizes) |b| {
            const sz = @max(b[1], 16);
            const buf = try device.buffer(sz, opts);
            @memset(buf.slice(u8, sz), 0);
            @field(s, b[0]) = buf;
            made[n] = buf;
            n += 1;
        }
        return s;
    }

    pub fn deinit(s: *Scratch) void {
        const info = @typeInfo(Scratch).@"struct";
        inline for (info.field_names, info.field_types) |f, T| if (T == mtl.Buffer) @field(s, f).deinit();
    }

    pub fn buffers(s: *const Scratch, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        const info = @typeInfo(Scratch).@"struct";
        inline for (info.field_names, info.field_types) |f, T| if (T == mtl.Buffer) try out.append(gpa, @field(s, f));
    }

    pub fn ref(s: *const Scratch, comptime name: []const u8) Ref {
        return .{ .buf = @field(s, name) };
    }

    pub fn fp8ScratchRows(s: *const Scratch, c: *const Config, rows_n: u32) kernels.Kernels.Fp8Scratch {
        const pairs: usize = @as(usize, rows_n) * c.topk;
        const max_tiles: usize = @min(pairs, @as(usize, c.experts) + pairs / 16);
        const tiles_b = align16(max_tiles * @sizeOf(kernels.Fp8Tile));
        const members_off = tiles_b;
        const tc_off = members_off + align16(pairs * 4);
        const slot_out_off = tc_off + 16;
        const b = s.work_sc;
        return .{
            .tiles = .{ .buf = b, .off = 0 },
            .members = .{ .buf = b, .off = members_off },
            .tile_count = .{ .buf = b, .off = tc_off },
            .slot_out = .{ .buf = b, .off = slot_out_off },
        };
    }

    /// The routed TFQ6 experts' working memory for `rows_n` rows, laid out in `work_sc` as FP8's is.
    pub fn tfq6ScratchRows(s: *const Scratch, c: *const Config, rows_n: u32) tfq6_kernels.Scratch {
        return tfq6_kernels.Scratch.of(s.work_sc, rows_n, c.topk, c.hidden, c.moe_inter);
    }

    pub fn exl3ScratchRows(s: *const Scratch, c: *const Config, rows_n: u32) exl3_mod.Scratch {
        const need = exl3_mod.scratchBytes(rows_n, c.hidden, c.moe_inter, c.topk);
        if (rows_n > s.rows_max or @as(u64, rows_n) * @as(u64, c.topk) > max_routed_pairs or need > s.work_bytes) {
            @panic("ling: EXL3 routed scratch exceeds work_sc or pair cap");
        }
        return exl3_mod.scratchSlice(s.work_sc, rows_n, c.hidden, c.moe_inter, c.topk);
    }

    pub fn fitq2ScratchRows(s: *const Scratch, c: *const Config, rows_n: u32) fitq2_exec.Scratch {
        const need = fitq2_exec.scratchBytes(rows_n, c.hidden, c.moe_inter, c.experts, c.topk);
        if (rows_n > s.rows_max or @as(u64, rows_n) * @as(u64, c.topk) > max_routed_pairs or need > s.work_bytes) {
            @panic("ling: FITQ2 routed scratch exceeds work_sc or pair cap");
        }
        return fitq2_exec.scratchSlice(s.work_sc, rows_n, c.hidden, c.moe_inter, c.experts, c.topk);
    }

    fn computeInvFreqs(s: *const Scratch, c: *const Config, inv_freqs: *[64]f64) void {
        const half_rope: usize = c.rope_dim / 2;
        const dim_f: f64 = @floatFromInt(c.rope_dim);
        const theta = c.rope_theta;
        const yarn = s.yarn_factor;
        if (yarn > 1.0) {
            const log_theta = @log(theta);
            const orig_f: f64 = @floatFromInt(s.trained_ctx);
            const low_raw = (dim_f * @log(orig_f / (32.0 * 2.0 * std.math.pi))) / (2.0 * log_theta);
            const high_raw = (dim_f * @log(orig_f / (1.0 * 2.0 * std.math.pi))) / (2.0 * log_theta);
            const low: f64 = @max(0.0, @floor(low_raw));
            const high: f64 = @min(dim_f - 1.0, @ceil(high_raw));
            const span: f64 = @max(high - low, 0.001);
            for (0..half_rope) |i| {
                const base_inv = 1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / dim_f);
                const ramp = std.math.clamp((@as(f64, @floatFromInt(i)) - low) / span, 0.0, 1.0);
                inv_freqs[i] = (base_inv / yarn) * ramp + base_inv * (1.0 - ramp);
            }
        } else {
            for (0..half_rope) |i| inv_freqs[i] = 1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / dim_f);
        }
    }

    /// Write `(slot, pos)` pairs and YaRN/MRoPE cos/sin angles into `mrows` and `angles` starting at `row_off`.
    pub fn writeMlaRows(s: *Scratch, state: *const State, row_off: u32, slots: []const u32, positions: []const u32) !void {
        return s.writeMlaRowsWithVision(state, row_off, slots, positions, &.{});
    }

    pub fn writeMlaRowsWithVision(s: *Scratch, state: *const State, row_off: u32, slots: []const u32, positions: []const u32, visions: []const SlotVision) !void {
        if (slots.len != positions.len) return error.RoundTooLarge;
        const total = row_off + @as(u32, @intCast(slots.len));
        if (total > s.rows_max) return error.RoundTooLarge;
        const mr = s.mrows.slice(kernels.MlaRow, total);
        const ang = s.angles.slice(f32, @as(usize, total) * state.cfg.rope_dim);
        var inv_freqs: [64]f64 = undefined;
        s.computeInvFreqs(&state.cfg, &inv_freqs);
        var min_pos: u32 = if (row_off == 0) std.math.maxInt(u32) else s.min_pos;
        var max_pos: u32 = if (row_off == 0) 0 else s.max_pos;
        for (slots, positions, 0..) |sl, pos, r| {
            if (pos >= state.limits.max_ctx) return error.ContextFull;
            if (pos < min_pos) min_pos = pos;
            if (pos > max_pos) max_pos = pos;
            const row_idx = row_off + @as(u32, @intCast(r));
            mr[row_idx] = .{ .slot = sl, .pos = pos };
            const vis = if (sl < visions.len) visions[sl] else SlotVision{};
            const p3 = slotPos3(vis, state.streams[sl].mrope_delta, pos);
            writeRowAngles(ang, row_idx, state.cfg.rope_dim, state.cfg.mrope_section, &inv_freqs, p3);
        }
        s.min_pos = if (min_pos == std.math.maxInt(u32)) 0 else min_pos;
        s.max_pos = max_pos;
    }

    pub fn load(s: *Scratch, state: *const State, segs: []const Segment, tokens: []const u32) !void {
        return s.loadWithVision(state, segs, tokens, &.{});
    }

    pub fn loadWithVision(s: *Scratch, state: *const State, segs: []const Segment, tokens: []const u32, visions: []const SlotVision) !void {
        var rows: u32 = 0;
        for (segs) |g| rows += g.rows;
        if (rows == 0 or rows != tokens.len or rows > s.rows_max) return error.RoundTooLarge;
        @memcpy(s.ids.slice(u32, rows), tokens);
        const ks = s.kseg.slice(kernels.KdaSeg, segs.len);
        const cs: ?[]kernels.CsaSeg = if (state.cfg.hasCsaIndexer()) s.csa_segs.slice(kernels.CsaSeg, segs.len) else null;
        const mr = s.mrows.slice(kernels.MlaRow, rows);
        const ang = s.angles.slice(f32, @as(usize, rows) * state.cfg.rope_dim);
        var inv_freqs: [64]f64 = undefined;
        s.computeInvFreqs(&state.cfg, &inv_freqs);
        var first: u32 = 0;
        var min_pos: u32 = std.math.maxInt(u32);
        var max_pos: u32 = 0;
        for (segs, 0..) |g, j| {
            const st = state.streams[g.slot];
            if (!g.commit and g.rows > state.limits.log_rows) return error.WindowTooLarge;
            if (st.pos + g.rows > state.limits.max_ctx) return error.ContextFull;
            ks[j] = .{ .first = first, .rows = g.rows, .kept = st.kept, .flags = if (g.commit) kernels.seg_commit else 0, .slot = g.slot };
            if (cs) |cs_s| cs_s[j] = .{ .first = first, .rows = g.rows, .slot = g.slot };
            const vis = if (g.slot < visions.len) visions[g.slot] else SlotVision{};
            for (0..g.rows) |r| {
                const pos = st.pos + @as(u32, @intCast(r));
                if (pos < min_pos) min_pos = pos;
                if (pos > max_pos) max_pos = pos;
                const row_idx = first + @as(u32, @intCast(r));
                mr[row_idx] = .{ .slot = g.slot, .pos = pos };
                const p3 = slotPos3(vis, st.mrope_delta, pos);
                writeRowAngles(ang, row_idx, state.cfg.rope_dim, state.cfg.mrope_section, &inv_freqs, p3);
            }
            first += g.rows;
        }
        s.rows = rows;
        s.nseg = @intCast(segs.len);
        s.min_pos = if (min_pos == std.math.maxInt(u32)) 0 else min_pos;
        s.max_pos = max_pos;
        s.kda_fast_prefill = (segs.len == 1 and rows >= 3 and segs[0].commit and state.streams[segs[0].slot].kept == 0);
    }

    pub fn mlaScale(s: *const Scratch, c: *const Config) f32 {
        if (s.yarn_factor > 1.0) {
            const ms = 0.1 * @log(s.yarn_factor) + 1.0;
            return @floatCast(@as(f64, c.smScale()) * ms * ms);
        }
        return c.smScale();
    }
};

test "workScratchBytes sizes FP8 backbone with EXL3 and FITQ2 routed experts and enforces pair cap" {
    const t = std.testing;
    const json = try synth.configJsonOf(t.allocator, .tiny, .fp8_block128, 4);
    defer t.allocator.free(json);
    var why: config.Why = .{};
    const c = try config.parse(t.allocator, json, &why);
    try t.expectEqual(config.Quant.fp8_block128, c.quant);

    // At tiny Ling shape with FP8 config, EXL3 exceeds the KDA baseline at 32 and 16,384 rows.
    const fp8_32 = workScratchBytes(&c, .fp8, 32);
    const exl3_need_32 = exl3_mod.scratchBytes(32, c.hidden, c.moe_inter, c.topk);
    const exl3_32 = try validateWorkScratch(&c, .exl3, 32);
    const fq2_need_32 = fitq2_exec.scratchBytes(32, c.hidden, c.moe_inter, c.experts, c.topk);
    const fq2_32 = try validateWorkScratch(&c, .fitq2, 32);
    try t.expectEqual(@as(usize, 2_359_552), fp8_32);
    try t.expectEqual(@as(usize, 2_365_760), exl3_need_32);
    try t.expectEqual(exl3_need_32, exl3_32);
    try t.expect(exl3_32 > fp8_32);
    try t.expect(fq2_32 >= fq2_need_32);

    try t.expectEqual(@as(usize, 1_207_959_808), workScratchBytes(&c, .fp8, 16384));
    try t.expectEqual(@as(usize, 1_211_105_600), workScratchBytes(&c, .exl3, 16384));
    try t.expect(workScratchBytes(&c, .exl3, 16384) > workScratchBytes(&c, .fp8, 16384));

    // validateWorkScratch refuses > 65,535 routed pairs for EXL3/FITQ2 while allowing <= 65,535.
    try t.expectError(error.RoundTooLarge, validateWorkScratch(&c, .exl3, 16384));
    try t.expectError(error.RoundTooLarge, validateWorkScratch(&c, .fitq2, 16384));
    try t.expectError(error.RoundTooLarge, validateWorkScratch(&c, .exl3, 8192));
    try t.expectError(error.RoundTooLarge, validateWorkScratch(&c, .fitq2, 8192));
    try t.expectError(error.RoundTooLarge, validateWorkScratch(&c, .fp8, 0));
    try t.expect((try validateWorkScratch(&c, .fp8, 16384)) == 1_207_959_808);
    const exl3_8191 = try validateWorkScratch(&c, .exl3, 8191);
    const fq2_8191 = try validateWorkScratch(&c, .fitq2, 8191);
    try t.expect(exl3_8191 >= exl3_mod.scratchBytes(8191, c.hidden, c.moe_inter, c.topk));
    try t.expect(fq2_8191 >= fitq2_exec.scratchBytes(8191, c.hidden, c.moe_inter, c.experts, c.topk));

    // When MoE width dominates KDA, FITQ2 routed sizing grows above the FP8/KDA baseline too.
    var wide_moe = c;
    wide_moe.kda_heads = 2;
    wide_moe.moe_inter = 1280;
    const wide_fp8 = workScratchBytes(&wide_moe, .fp8, 32);
    const wide_fq2_need = fitq2_exec.scratchBytes(32, wide_moe.hidden, wide_moe.moe_inter, wide_moe.experts, wide_moe.topk);
    const wide_fq2 = try validateWorkScratch(&wide_moe, .fitq2, 32);
    try t.expect(wide_fq2 >= wide_fq2_need);
    try t.expect(wide_fq2 > wide_fp8);

    // Host slice checks assert routed slices stay inside work_sc bounds.
    var s: Scratch = undefined;
    s.rows_max = 32;
    s.work_sc = .{ .id = @ptrFromInt(0x1000) };
    s.work_bytes = exl3_32;
    const ex_sl = s.exl3ScratchRows(&c, 32);
    try t.expect(ex_sl.bcount.off < exl3_32);
    s.work_bytes = fq2_32;
    const fq_sl = s.fitq2ScratchRows(&c, 32);
    try t.expect(fq_sl.part.off < fq2_32);
}
