//! One forward round for Ling-3.1/3.2 (KDA + MLA + Dense + EXL3/BF16 MoE + LM head) in a single command buffer.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const kernels = @import("native_kernels.zig");
const Graph = @import("native_graph.zig").Graph;
const Layer = @import("native_graph.zig").Layer;
const Linear = @import("native_graph.zig").Linear;
const State = @import("native_state.zig").State;
const Ref = kernels.Ref;

pub const Segment = struct { slot: u32, rows: u32, commit: bool };
pub const LogitsMode = enum { all, last, none, last_and_hidden, hidden_only };

pub const VisionSpan = struct { at: u32, n: u32, row: u32 };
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

pub const SampleSpan = struct {
    first: u32,
    count: u32,
};
const DfTapArgs = extern struct { rows: u32, hidden: u32, streams: u32, taps: u32, at: u32, mode: u32 };

fn slotPos3(vis: SlotVision, mrope_delta: i32, seq_pos: u32) [3]i32 {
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

/// Write Ling-3.2-flash MRoPE angles for one row: mrope_section=[8, 12, 12] -> [H+W interleaved (0..23), T block (24..31)].
fn writeRowAngles(ang: []f32, row_idx: u32, rope_dim: u32, inv_freqs: *const [64]f64, p3: [3]i32) void {
    const half_rope: usize = rope_dim / 2;
    const base = @as(usize, row_idx) * rope_dim;
    for (0..half_rope) |i| {
        const axis: usize = if (half_rope == 32) (if (i < 24) (if ((i & 1) == 0) 1 else 2) else 0) else 0;
        const angle = @as(f64, @floatFromInt(p3[axis])) * inv_freqs[i];
        ang[base + i * 2] = @floatCast(@cos(angle));
        ang[base + i * 2 + 1] = @floatCast(@sin(angle));
    }
}

fn hasVisionOverlap(vc: VisionCopy, rows_n: u32) bool {
    const c_lo = vc.chunk_pos;
    const c_hi = c_lo + rows_n;
    for (vc.spans) |sp| {
        if (sp.at < c_hi and c_lo < sp.at + sp.n) return true;
    }
    return false;
}

fn blitVisionSpans(cb: mtl.CommandBuffer, vc: VisionCopy, dst: mtl.Buffer, rows_n: u32, hidden: u32) void {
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

pub const Scratch = struct {
    rows_max: u32,
    rows: u32 = 0,
    nseg: u32 = 0,
    kda_fast_prefill: bool = false,
    yarn_factor: f64 = 1.0,
    trained_ctx: u32 = 262144,
    ids: mtl.Buffer,
    kseg: mtl.Buffer,
    mrows: mtl.Buffer,
    angles: mtl.Buffer,
    x: mtl.Buffer,
    xin: mtl.Buffer,
    delta: mtl.Buffer,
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
    rlogits: mtl.Buffer,
    tids: mtl.Buffer,
    tw: mtl.Buffer,
    dgate: mtl.Buffer,
    dup: mtl.Buffer,
    dact: mtl.Buffer,
    sh: mtl.Buffer,
    bf16_act: mtl.Buffer,
    exl3_sc: mtl.Buffer,
    logits: mtl.Buffer,
    tokens: mtl.Buffer,
    sample_seeds: mtl.Buffer,
    sample_pos: mtl.Buffer,
    sample_cfg: mtl.Buffer,
    sample_kcap: mtl.Buffer,
    part: mtl.Buffer,

    pub fn init(device: mtl.Device, c: *const Config, rows_max: u32) !Scratch {
        return initOpts(device, c, rows_max, rows_max, rows_max, true);
    }

    pub fn initOpts(device: mtl.Device, c: *const Config, rows_max: u32, logits_rows: u32, partial_rows: u32, need_part: bool) !Scratch {
        const R: usize = (rows_max + 31) / 32 * 32;
        const LR: usize = @max(@as(usize, logits_rows), 1);
        const PR: usize = @max(@as(usize, partial_rows), 1);
        const H: usize = c.hidden;
        const W: usize = @as(usize, c.kda_heads) * c.kda_dim;
        const P = R * c.topk;
        const heads: usize = c.mla_heads;
        const max_inter: usize = @max(c.dense_inter, c.shared_inter);

        // EXL3 MoE scratch: act_rot + max(xrg + xru + sg + su, sd) + buckets/bpairs/p2s/bcount
        const act_b = align16(P * c.moe_inter * 2);
        const s1 = align16(P * H * 2) * 2 + align16(P * c.moe_inter * 2) * 2;
        const s2 = align16(P * H * 2);
        const bkt_b = align16(P * 16) + align16(P * 4) * 2 + 64;
        const kda_pf_bytes = align16(R * W * 4) * 5 + align16(R * c.kda_heads * 4) + 256;
        const kda_dec_bytes = align16(R * W * 4) * 3 + align16(R * 3 * W * 2) + align16(R * 9 * W * 2) + 256;
        const kda_chunk_bytes = kernels.Kernels.kdaChunkLayout(@intCast(R), c.kda_heads).total_bytes + 256;
        const mla_qpack_bytes = align16(R * heads * (c.kv_lora + c.rope_dim) * 2) + 256;
        const exl3_bytes = @max(@max(act_b + @max(s1, s2) + bkt_b + 256, @max(@max(kda_pf_bytes, kda_dec_bytes), kda_chunk_bytes)), mla_qpack_bytes);

        var s: Scratch = undefined;
        s.rows_max = rows_max;
        s.rows = 0;
        s.nseg = 0;
        s.kda_fast_prefill = false;
        s.yarn_factor = 1.0;
        s.trained_ctx = 262144;
        const sizes = .{
            .{ "ids", R * 4 },
            .{ "kseg", R * @sizeOf(kernels.KdaSeg) },
            .{ "mrows", R * @sizeOf(kernels.MlaRow) },
            .{ "angles", R * c.rope_dim * 4 },
            .{ "x", R * H * 2 },
            .{ "xin", R * H * 2 },
            .{ "delta", R * H * 2 },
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
            .{ "partial", @max(PR * kernels.mla_splits, @as(usize, 64) * kernels.mla_splits_v2) * heads * (c.kv_lora + 2) * 4 },
            .{ "olat", R * heads * c.kv_lora * 4 },
            .{ "rlogits", R * c.experts * 4 },
            .{ "tids", P * 4 },
            .{ "tw", P * 4 },
            .{ "dgate", R * @max(max_inter, 16) * 2 },
            .{ "dup", R * @max(max_inter, 16) * 2 },
            .{ "dact", R * @max(max_inter, 16) * 2 },
            .{ "sh", R * H * 2 },
            .{ "bf16_act", P * c.moe_inter * 2 },
            .{ "exl3_sc", exl3_bytes },
            .{ "logits", LR * c.vocab * 2 },
            .{ "tokens", LR * 4 },
            .{ "sample_seeds", LR * 2 * 4 },
            .{ "sample_pos", LR * 4 },
            .{ "sample_cfg", LR * 4 * 4 },
            .{ "sample_kcap", LR * 4 },
            .{ "part", if (need_part) kernels.partFloats(rows_max) * 4 else 16 },
        };
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        inline for (sizes) |b| {
            const sz = @max(b[1], 16);
            const buf = try device.buffer(sz, opts);
            // Pre-fault shared scratch pages once at startup so the first 4K prefill never pays a ~400ms macOS zero-page fault tax.
            @memset(buf.slice(u8, sz), 0);
            @field(s, b[0]) = buf;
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

    pub fn exl3Scratch(s: *const Scratch, c: *const Config) kernels.Kernels.Exl3Scratch {
        return s.exl3ScratchRows(c, s.rows);
    }

    pub fn exl3ScratchRows(s: *const Scratch, c: *const Config, rows_n: u32) kernels.Kernels.Exl3Scratch {
        const pairs: usize = @as(usize, rows_n) * c.topk;
        const hidden: usize = c.hidden;
        const inter: usize = c.moe_inter;
        const act_bytes = align16(pairs * inter * 2);
        const xrg = act_bytes;
        const xru = xrg + align16(pairs * hidden * 2);
        const sg = xru + align16(pairs * hidden * 2);
        const su = sg + align16(pairs * inter * 2);
        const stage1 = align16(pairs * hidden * 2) * 2 + align16(pairs * inter * 2) * 2;
        const stage2 = align16(pairs * hidden * 2);
        const buckets = act_bytes + @max(stage1, stage2);
        const bpairs = buckets + align16(pairs * 16);
        const p2s = bpairs + align16(pairs * 4);
        const bcount = p2s + align16(pairs * 4);
        const b = s.exl3_sc;
        return .{
            .act = .{ .buf = b, .off = 0 },
            .xrg = .{ .buf = b, .off = xrg },
            .xru = .{ .buf = b, .off = xru },
            .sg = .{ .buf = b, .off = sg },
            .su = .{ .buf = b, .off = su },
            .sd = .{ .buf = b, .off = act_bytes },
            .buckets = .{ .buf = b, .off = buckets },
            .bpairs = .{ .buf = b, .off = bpairs },
            .p2s = .{ .buf = b, .off = p2s },
            .bcount = .{ .buf = b, .off = bcount },
        };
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
            for (0..half_rope) |i| {
                inv_freqs[i] = 1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / dim_f);
            }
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
        for (slots, positions, 0..) |sl, pos, r| {
            if (pos >= state.limits.max_ctx) return error.ContextFull;
            const row_idx = row_off + @as(u32, @intCast(r));
            mr[row_idx] = .{ .slot = sl, .pos = pos };
            const vis = if (sl < visions.len) visions[sl] else SlotVision{};
            const p3 = slotPos3(vis, state.streams[sl].mrope_delta, pos);
            writeRowAngles(ang, row_idx, state.cfg.rope_dim, &inv_freqs, p3);
        }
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
        const mr = s.mrows.slice(kernels.MlaRow, rows);
        const ang = s.angles.slice(f32, @as(usize, rows) * state.cfg.rope_dim);
        var inv_freqs: [64]f64 = undefined;
        s.computeInvFreqs(&state.cfg, &inv_freqs);
        var first: u32 = 0;
        for (segs, 0..) |g, j| {
            const st = state.streams[g.slot];
            if (!g.commit and g.rows > state.limits.log_rows) return error.WindowTooLarge;
            if (st.pos + g.rows > state.limits.max_ctx) return error.ContextFull;
            ks[j] = .{ .first = first, .rows = g.rows, .kept = st.kept, .flags = if (g.commit) kernels.seg_commit else 0, .slot = g.slot };
            const vis = if (g.slot < visions.len) visions[g.slot] else SlotVision{};
            for (0..g.rows) |r| {
                const pos = st.pos + @as(u32, @intCast(r));
                const row_idx = first + @as(u32, @intCast(r));
                mr[row_idx] = .{ .slot = g.slot, .pos = pos };
                const p3 = slotPos3(vis, st.mrope_delta, pos);
                writeRowAngles(ang, row_idx, state.cfg.rope_dim, &inv_freqs, p3);
            }
            first += g.rows;
        }
        s.rows = rows;
        s.nseg = @intCast(segs.len);
        s.kda_fast_prefill = (segs.len == 1 and rows >= 16 and segs[0].commit and state.streams[segs[0].slot].kept == 0);
    }

    pub fn mlaScale(s: *const Scratch, c: *const Config) f32 {
        if (s.yarn_factor > 1.0) {
            const ms = 0.1 * @log(s.yarn_factor) + 1.0;
            return @floatCast(@as(f64, c.smScale()) * ms * ms);
        }
        return c.smScale();
    }
};

fn linearProjRows(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    in: Ref,
    w: Linear,
    out: Ref,
    rows_n: u32,
    K: u32,
    N: u32,
    x_stride: u32,
    y_stride: u32,
    f32_out: bool,
) void {
    if (rows_n <= 16 and (K & 255) == 0) {
        const qa = kernels.QuantArgs{
            .rows = rows_n,
            .n = N,
            .k = K,
            .ldx = x_stride,
            .ldy = y_stride,
            .col_off = 0,
        };
        if (!f32_out) {
            switch (w.kind) {
                .q8 => {
                    k.q8Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, qa);
                    return;
                },
                .q4 => {
                    k.q4Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, qa);
                    return;
                },
                .q4_g64 => {
                    k.q4g64Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, qa);
                    return;
                },
                .none => {},
            }
        }
        if (g.row_major_bf16) {
            k.bf16RowProj(e, in, .{ .buf = w.bf16 }, out, f32_out, qa);
            return;
        }
    }
    if (!f32_out and rows_n > 16 and rows_n <= 64 and w.kind == .q4_g64 and k.canUseQ4g64Packed(N, K)) {
        k.q4g64Proj(e, in, .{ .buf = w.wq.? }, .{ .buf = w.sc.? }, out, .{
            .rows = rows_n,
            .n = N,
            .k = K,
            .ldx = x_stride,
            .ldy = y_stride,
            .col_off = 0,
        });
        return;
    }
    if (g.row_major_bf16 and k.bf16_nax != null and x_stride == K) {
        k.bf16NaxGemm(e, in, .{ .buf = w.bf16 }, out, f32_out, .{
            .rows = rows_n,
            .n = N,
            .k = K,
            .ldy = y_stride,
        });
        return;
    }
    k.rows(e, in, .{ .buf = w.bf16 }, out, sc.ref("part"), f32_out, .{
        .K = K,
        .N = N,
        .rows = rows_n,
        .x_stride = x_stride,
        .y_stride = y_stride,
    });
}

fn linearProj(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    in: Ref,
    w: Linear,
    out: Ref,
    K: u32,
    N: u32,
    x_stride: u32,
    y_stride: u32,
    f32_out: bool,
) void {
    linearProjRows(k, g, sc, e, in, w, out, sc.rows, K, N, x_stride, y_stride, f32_out);
}

fn canGuSwiglu(k: *const kernels.Kernels, rows_n: u32, gate: Linear, up: Linear, K: u32, N: u32) bool {
    const use_ks4 = gate.kind != .q4_g64 and k.bf16_nax != null and rows_n >= 1 and rows_n <= 16 and N >= 2048 and (N & 31) == 0;
    return !use_ks4 and rows_n <= 16 and gate.kind != .none and gate.kind == up.kind and K >= 1024 and (K & 1023) == 0;
}

fn guSwigluRows(
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    in: Ref,
    gate: Linear,
    up: Linear,
    out: Ref,
    rows_n: u32,
    K: u32,
    N: u32,
    limit: f32,
) void {
    const qa = kernels.QuantArgs{
        .rows = rows_n,
        .n = N,
        .k = K,
        .ldx = K,
        .ldy = N,
        .col_off = 0,
        .limit = limit,
    };
    switch (gate.kind) {
        .q8 => k.q8GuSwiglu(e, in, .{ .buf = gate.wq.? }, .{ .buf = gate.sc.? }, .{ .buf = up.wq.? }, .{ .buf = up.sc.? }, out, qa),
        .q4 => k.q4GuSwiglu(e, in, .{ .buf = gate.wq.? }, .{ .buf = gate.sc.? }, .{ .buf = up.wq.? }, .{ .buf = up.sc.? }, out, qa),
        .q4_g64 => k.q4g64GuSwiglu(e, in, .{ .buf = gate.wq.? }, .{ .buf = gate.sc.? }, .{ .buf = up.wq.? }, .{ .buf = up.sc.? }, out, qa),
        .none => unreachable,
    }
}

fn encodeLayer(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    e: mtl.ComputeEncoder,
    li: u32,
    w: *const Layer,
    next_in_norm: ?mtl.Buffer,
    mla_cache_addr: u64,
    rows_n: u32,
    nseg: u32,
    mrows_ref: Ref,
    angles_ref: Ref,
) void {
    const c = &g.c;
    const H = c.hidden;
    const xin = sc.ref("xin");

    // Pre-condition: `xin` already holds RMSNorm(x, w.in_norm) and a barrier has executed.

    // 1. Attention (KDA or MLA) -> delta
    switch (w.attn) {
        .kda => |*a| {
            const W = c.kda_heads * c.kda_dim;
            // All 4 input projections read `xin` and write disjoint buffers concurrently.
            linearProjRows(k, g, sc, e, xin, a.qkv, sc.ref("proj"), rows_n, H, 3 * W, H, 3 * W, false);
            linearProjRows(k, g, sc, e, xin, a.f, sc.ref("f"), rows_n, H, W, H, W, false);
            linearProjRows(k, g, sc, e, xin, a.b, sc.ref("braw"), rows_n, H, c.kda_heads, H, c.kda_heads, false);
            linearProjRows(k, g, sc, e, xin, a.g, sc.ref("g2"), rows_n, H, W, H, W, false);
            e.barrier();

            const kda_a = kernels.KdaArgs{
                .heads = c.kda_heads,
                .head0 = 0,
                .proj_stride = 3 * W,
                .gate_stride = W,
                .out_stride = W,
                .log_rows = st.limits.log_rows,
                .lower_bound = c.lower_bound,
                .eps = c.eps,
            };
            if (sc.kda_fast_prefill) {
                if (rows_n >= 64 and k.kda_chunk_prep != null and k.kda_chunk_wy != null and k.kda_chunk_recur != null and std.c.getenv("TF_LING_NO_KDA_CHUNK") == null) {
                    k.kdaPrefillChunkNax(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.exl3_sc, rows_n, st.kdaState(li), a.ptrs, kda_a);
                } else {
                    k.kdaPrefill(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.exl3_sc, rows_n, st.kdaState(li), a.ptrs, kda_a);
                }
            } else {
                k.kdaDecodeVsplit(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.exl3_sc, rows_n, nseg, st.kdaState(li), a.ptrs, kda_a);
            }
            e.barrier();

            linearProjRows(k, g, sc, e, sc.ref("y"), a.o, sc.ref("delta"), rows_n, W, H, W, H, false);
            e.barrier();
        },
        .mla => |*a| {
            const qw = c.mla_heads * c.qkDim();
            const ow = c.mla_heads * c.v_dim;
            const kv_w = c.kv_lora + c.rope_dim;
            const ma = kernels.MlaArgs{
                .cache = mla_cache_addr,
                .slot_keys = st.limits.max_ctx,
                .heads = c.mla_heads,
                .head0 = 0,
                .rows = rows_n,
                .q_stride = qw,
                .kv_stride = kv_w,
                .gate_stride = ow,
                .out_stride = ow,
                .eps = c.eps,
                .scale = sc.mlaScale(c),
            };

            if (c.q_lora > 0) {
                linearProjRows(k, g, sc, e, xin, a.qa.?, sc.ref("qa"), rows_n, H, c.q_lora, H, c.q_lora, false);
                linearProjRows(k, g, sc, e, xin, a.kva, sc.ref("kv"), rows_n, H, kv_w, H, kv_w, false);
                if (a.g) |gp| linearProjRows(k, g, sc, e, xin, gp, sc.ref("mgate"), rows_n, H, c.mla_heads, H, c.mla_heads, false);
                e.barrier();

                k.rmsNorm(e, sc.ref("qa"), .{ .buf = a.qa_norm.? }, sc.ref("qan"), rows_n, .{ .D = c.q_lora, .x_stride = c.q_lora, .y_stride = c.q_lora, .eps = c.eps });
                k.mlaCache(e, sc.ref("kv"), .{ .buf = a.kva_norm }, mrows_ref, ma);
                if (a.g != null) k.mlaGateExpand(e, sc.ref("mgate"), sc.ref("g2"), ma);
                e.barrier();

                linearProjRows(k, g, sc, e, sc.ref("qan"), a.qb, sc.ref("q"), rows_n, c.q_lora, qw, c.q_lora, qw, false);
                k.mlaRopeCache(e, mrows_ref, angles_ref, ma);
                e.barrier();
            } else {
                linearProjRows(k, g, sc, e, xin, a.qb, sc.ref("q"), rows_n, H, qw, H, qw, false);
                linearProjRows(k, g, sc, e, xin, a.kva, sc.ref("kv"), rows_n, H, kv_w, H, kv_w, false);
                if (a.g) |gp| linearProjRows(k, g, sc, e, xin, gp, sc.ref("mgate"), rows_n, H, c.mla_heads, H, c.mla_heads, false);
                e.barrier();

                k.mlaCache(e, sc.ref("kv"), .{ .buf = a.kva_norm }, mrows_ref, ma);
                if (a.g != null) k.mlaGateExpand(e, sc.ref("mgate"), sc.ref("g2"), ma);
                e.barrier();

                k.mlaRopeCache(e, mrows_ref, angles_ref, ma);
                e.barrier();
            }

            // mlaQlat reads q[0..nope], mlaRopeQ rotates q[nope..qd] in place: disjoint slices.
            if (k.mla_qlat_nax != null) {
                k.mlaQlatNax(e, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
            } else {
                k.mlaQlat(e, sc.ref("q"), .{ .buf = a.kvb }, sc.ref("qlat"), ma);
            }
            k.mlaRopeQ(e, sc.ref("q"), angles_ref, ma);
            e.barrier();

            if (k.mla_nax_v2 != null and k.mla_qpack_nax != null and nseg == 1 and rows_n > 16) {
                k.mlaAttendNaxV2(e, sc.ref("q"), sc.ref("qlat"), sc.ref("exl3_sc"), mrows_ref, sc.ref("olat"), ma);
                e.barrier();
            } else if (k.mla_nax != null and nseg == 1 and rows_n > 16) {
                k.mlaAttendNax(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("olat"), ma);
                e.barrier();
            } else if (k.mla_decode_nax_v2 != null and k.mla_qpack_dec != null and k.mla_merge_v2 != null) {
                const n_splits: u32 = if (rows_n <= 64) kernels.mla_splits_v2 else kernels.mla_splits;
                k.mlaDecodeNaxV2(e, sc.ref("q"), sc.ref("qlat"), sc.ref("exl3_sc"), mrows_ref, sc.ref("partial"), sc.ref("olat"), ma, n_splits);
                e.barrier();
            } else {
                if (k.mla_decode_nax != null) {
                    k.mlaDecodeNax(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("partial"), ma);
                } else {
                    k.mlaAttend(e, sc.ref("q"), sc.ref("qlat"), mrows_ref, sc.ref("partial"), ma);
                }
                e.barrier();

                k.mlaMerge(e, sc.ref("partial"), mrows_ref, sc.ref("olat"), ma);
                e.barrier();
            }

            if (k.mla_uv_nax != null and rows_n > 16) {
                k.mlaUvNax(e, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
            } else if (k.mla_uv_nax_ks4 != null and rows_n <= 16) {
                k.mlaUvNaxKs4(e, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
            } else {
                k.mlaUv(e, sc.ref("olat"), .{ .buf = a.kvb }, sc.ref("g2"), sc.ref("y"), ma);
            }
            e.barrier();

            linearProjRows(k, g, sc, e, sc.ref("y"), a.o, sc.ref("delta"), rows_n, ow, H, ow, H, false);
            e.barrier();
        },
    }

    // 2. Fused residual add + post-attention RMSNorm: x += delta; xin = rmsNorm(x, post_norm)
    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = w.post_norm }, xin, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();

    // 3. MLP (Dense or MoE) -> delta
    const lim = c.layerLimits(li);
    const nax_gu_ok = g.row_major_bf16 and k.bf16_nax != null and rows_n > 16;
    switch (w.mlp) {
        .dense => |*d| {
            if (canGuSwiglu(k, rows_n, d.gate, d.up, H, c.dense_inter)) {
                guSwigluRows(k, e, xin, d.gate, d.up, sc.ref("dact"), rows_n, H, c.dense_inter, lim.dense);
                e.barrier();
            } else if (nax_gu_ok) {
                k.bf16NaxGuSwiglu(e, xin, .{ .buf = d.gate.bf16 }, .{ .buf = d.up.bf16 }, sc.ref("dact"), .{
                    .rows = rows_n,
                    .n = c.dense_inter,
                    .k = H,
                    .ldy = c.dense_inter,
                    .limit = lim.dense,
                });
                e.barrier();
            } else {
                linearProjRows(k, g, sc, e, xin, d.gate, sc.ref("dgate"), rows_n, H, c.dense_inter, H, c.dense_inter, false);
                linearProjRows(k, g, sc, e, xin, d.up, sc.ref("dup"), rows_n, H, c.dense_inter, H, c.dense_inter, false);
                e.barrier();
                k.swigluOp(e, sc.ref("dgate"), sc.ref("dup"), sc.ref("dact"), rows_n * c.dense_inter, lim.dense);
                e.barrier();
            }
            linearProjRows(k, g, sc, e, sc.ref("dact"), d.down, sc.ref("delta"), rows_n, c.dense_inter, H, c.dense_inter, H, false);
            e.barrier();
        },
        .moe => |*m| {
            const fused_q_sh = if (m.shared) |sh| canGuSwiglu(k, rows_n, sh.gate, sh.up, H, c.shared_inter) else false;
            const fused_nax_sh = !fused_q_sh and nax_gu_ok and m.shared != null;
            const fused_sh = fused_q_sh or fused_nax_sh;
            linearProjRows(k, g, sc, e, xin, m.router, sc.ref("rlogits"), rows_n, H, c.experts, H, c.experts, true);
            if (m.shared) |sh| {
                if (fused_q_sh) {
                    guSwigluRows(k, e, xin, sh.gate, sh.up, sc.ref("dact"), rows_n, H, c.shared_inter, lim.shared);
                } else if (fused_nax_sh) {
                    k.bf16NaxGuSwiglu(e, xin, .{ .buf = sh.gate.bf16 }, .{ .buf = sh.up.bf16 }, sc.ref("dact"), .{
                        .rows = rows_n,
                        .n = c.shared_inter,
                        .k = H,
                        .ldy = c.shared_inter,
                        .limit = lim.shared,
                    });
                } else {
                    linearProjRows(k, g, sc, e, xin, sh.gate, sc.ref("dgate"), rows_n, H, c.shared_inter, H, c.shared_inter, false);
                    linearProjRows(k, g, sc, e, xin, sh.up, sc.ref("dup"), rows_n, H, c.shared_inter, H, c.shared_inter, false);
                }
            }
            e.barrier();

            const bias_ref: Ref = .{ .buf = m.bias orelse g.zero_bias };
            k.routeLing(e, sc.ref("rlogits"), bias_ref, sc.ref("tids"), sc.ref("tw"), .{
                .rows = @intCast(rows_n),
                .ne = @intCast(c.experts),
                .topk = @intCast(c.topk),
                .ng = @intCast(c.n_group),
                .keep = @intCast(c.topk_group),
                .scale = c.routed_scale,
            });
            if (m.shared != null and !fused_sh) {
                k.swigluOp(e, sc.ref("dgate"), sc.ref("dup"), sc.ref("dact"), rows_n * c.shared_inter, lim.shared);
            }
            e.barrier();

            switch (m.routed) {
                .exl3 => |ex| {
                    // Prep (optional bucket + rot_gu_in), then launch shared_down concurrently with exl3_gu!
                    k.exl3MoePrep(
                        e,
                        xin,
                        ex.slab,
                        .{ .buf = ex.gate },
                        .{ .buf = ex.up },
                        ex.nax_cb,
                        sc.ref("tids"),
                        sc.exl3ScratchRows(c, rows_n),
                        rows_n,
                        H,
                        c.moe_inter,
                        c.experts,
                        c.topk,
                        m.shared != null,
                        lim.routed,
                    );
                    if (m.shared) |sh| {
                        linearProjRows(k, g, sc, e, sc.ref("dact"), sh.down, sc.ref("sh"), rows_n, c.shared_inter, H, c.shared_inter, H, false);
                    }
                    k.exl3MoeBody(
                        e,
                        xin,
                        .{ .buf = ex.gate },
                        .{ .buf = ex.up },
                        .{ .buf = ex.down },
                        ex.nax_cb,
                        sc.ref("tids"),
                        sc.ref("tw"),
                        sc.ref("sh"),
                        sc.ref("delta"),
                        sc.exl3ScratchRows(c, rows_n),
                        rows_n,
                        H,
                        c.moe_inter,
                        c.experts,
                        c.topk,
                        m.shared != null,
                        lim.routed,
                    );
                },
                .bf16 => |bf| {
                    if (m.shared) |sh| {
                        linearProjRows(k, g, sc, e, sc.ref("dact"), sh.down, sc.ref("sh"), rows_n, c.shared_inter, H, c.shared_inter, H, false);
                        e.barrier();
                    }
                    e.useResource(bf.slab, mtl.ResourceUsage.read);
                    k.bf16Moe(e, xin, .{ .buf = bf.desc }, sc.ref("tids"), sc.ref("tw"), sc.ref("bf16_act"), sc.ref("sh"), sc.ref("delta"), .{
                        .rows = rows_n,
                        .hidden = H,
                        .inter = c.moe_inter,
                        .num_experts = c.experts,
                        .top_k = c.topk,
                        .has_shared = @intFromBool(m.shared != null),
                        .limit = lim.routed,
                    });
                },
            }
            e.barrier();
        },
    }

    // 4. Fused residual add + next layer's pre-attention RMSNorm (when there is a next layer).
    if (next_in_norm) |next_w| {
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = next_w }, xin, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        e.barrier();
    }
}

/// Encode one native MTP step (embed + enorm/hnorm + eh_proj + Layer 72 MLA/MoE + optional final_norm/lm_head/greedy).
pub fn encodeMtpStep(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    e: mtl.ComputeEncoder,
    ids_ref: Ref,
    h_in: Ref,
    mrows_ref: Ref,
    angles_ref: Ref,
    rows_n: u32,
    nseg: u32,
    out_rows: []const u32,
    h_out: Ref,
    tokens_out: Ref,
) void {
    const mtp = &g.mtp.?;
    const c = &g.c;
    const H = c.hidden;

    k.embedRows(e, ids_ref, .{ .buf = g.embed }, sc.ref("delta"), rows_n, H);
    e.barrier();

    // Concatenate enorm(embed) and hnorm(h_in) into sc.proj [rows_n, 2*H] concurrently.
    k.rmsNorm(e, sc.ref("delta"), .{ .buf = mtp.enorm }, sc.ref("proj"), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    k.rmsNorm(e, h_in, .{ .buf = mtp.hnorm }, sc.ref("proj").at(@as(usize, H) * 2), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    e.barrier();

    linearProjRows(k, g, sc, e, sc.ref("proj"), mtp.eh_proj, sc.ref("x"), rows_n, 2 * H, H, 2 * H, H, false);
    e.barrier();

    k.rmsNorm(e, sc.ref("x"), .{ .buf = mtp.layer.in_norm }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();

    encodeLayer(k, g, sc, st, e, c.layers, &mtp.layer, null, st.mtpMlaCache(), rows_n, nseg, mrows_ref, angles_ref);

    if (out_rows.len == 0) return;

    var contiguous = (out_rows.len == rows_n);
    if (contiguous) {
        for (out_rows, 0..) |r, idx| {
            if (r != idx) {
                contiguous = false;
                break;
            }
        }
    }
    if (contiguous) {
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = mtp.final_norm }, h_out, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    } else {
        for (out_rows, 0..) |r, oi| {
            const src_off = @as(usize, r) * H * 2;
            const dst_off = @as(usize, oi) * H * 2;
            k.addRmsNorm(e, sc.ref("x").at(src_off), sc.ref("delta").at(src_off), .{ .buf = mtp.final_norm }, h_out.at(dst_off), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        }
    }
    e.barrier();

    const out_n: u32 = @intCast(out_rows.len);
    linearProjRows(k, g, sc, e, h_out, g.lm_head, sc.ref("logits"), out_n, H, c.vocab, H, c.vocab, false);
    e.barrier();
    k.greedy(e, sc.ref("logits"), tokens_out, out_n, c.vocab);
    e.barrier();
}

/// Encode an MTP prefill absorb pass into `cb`, blitting image embeddings over placeholder tokens if needed.
pub fn encodeMtpPrefillAbsorb(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    ids_ref: Ref,
    h_in: Ref,
    mrows_ref: Ref,
    angles_ref: Ref,
    rows_n: u32,
    vis_copy: ?VisionCopy,
) void {
    const mtp = &g.mtp.?;
    const c = &g.c;
    const H = c.hidden;
    const do_blit = if (vis_copy) |vc| hasVisionOverlap(vc, rows_n) else false;
    var e = cb.compute(.concurrent);
    k.embedRows(e, ids_ref, .{ .buf = g.embed }, sc.ref("delta"), rows_n, H);
    if (do_blit) {
        e.end();
        blitVisionSpans(cb, vis_copy.?, sc.delta, rows_n, H);
        e = cb.compute(.concurrent);
    } else {
        e.barrier();
    }
    k.rmsNorm(e, sc.ref("delta"), .{ .buf = mtp.enorm }, sc.ref("proj"), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    k.rmsNorm(e, h_in, .{ .buf = mtp.hnorm }, sc.ref("proj").at(@as(usize, H) * 2), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    e.barrier();
    linearProjRows(k, g, sc, e, sc.ref("proj"), mtp.eh_proj, sc.ref("x"), rows_n, 2 * H, H, 2 * H, H, false);
    e.barrier();
    k.rmsNorm(e, sc.ref("x"), .{ .buf = mtp.layer.in_norm }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();
    encodeLayer(k, g, sc, st, e, c.layers, &mtp.layer, null, st.mtpMlaCache(), rows_n, 1, mrows_ref, angles_ref);
    e.end();
}

/// Encode a contiguous layer range `[start_layer, end_layer)` into `cb`, including embed at 0 and logits at end.
pub fn encodeRange(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    start_layer: usize,
    end_layer: usize,
    mode: LogitsMode,
) void {
    encodeRangeWithVision(k, g, sc, st, cb, start_layer, end_layer, mode, null);
}

pub fn encodeRangeWithVision(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    start_layer: usize,
    end_layer: usize,
    mode: LogitsMode,
    vis_copy: ?VisionCopy,
) void {
    encodeRangeFull(k, g, sc, st, cb, start_layer, end_layer, mode, vis_copy, null, &.{});
}

pub fn encodeRangeFull(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    start_layer: usize,
    end_layer: usize,
    mode: LogitsMode,
    vis_copy: ?VisionCopy,
    tap_cap: ?TapCapture,
    sample_spans: []const SampleSpan,
) void {
    const c = &g.c;
    const H = c.hidden;
    var e = cb.compute(.concurrent);
    if (start_layer == 0) {
        k.embedRows(e, sc.ref("ids"), .{ .buf = g.embed }, sc.ref("x"), sc.rows, H);
        const do_blit = if (vis_copy) |vc| hasVisionOverlap(vc, sc.rows) else false;
        if (do_blit) {
            e.end();
            blitVisionSpans(cb, vis_copy.?, sc.x, sc.rows, H);
            e = cb.compute(.concurrent);
        } else {
            e.barrier();
        }
        if (g.layers.len > 0) {
            k.rmsNorm(e, sc.ref("x"), .{ .buf = g.layers[0].in_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
            e.barrier();
        }
    }

    for (start_layer..end_layer) |i| {
        const next_w: ?mtl.Buffer = if (i + 1 < g.layers.len) g.layers[i + 1].in_norm else null;
        const mla_addr: u64 = if (g.layers[i].attn == .mla) st.mlaCache(@intCast(i)) else 0;
        encodeLayer(k, g, sc, st, e, @intCast(i), &g.layers[i], next_w, mla_addr, sc.rows, sc.nseg, sc.ref("mrows"), sc.ref("angles"));
        if (tap_cap) |tc| {
            const li: u32 = @intCast(i);
            for (tc.layers, 0..) |want, slot_idx| {
                if (want == li) {
                    const ta: DfTapArgs = .{
                        .rows = sc.rows,
                        .hidden = H,
                        .streams = 1,
                        .taps = @intCast(tc.layers.len),
                        .at = @intCast(slot_idx),
                        .mode = 0,
                    };
                    e.setPipeline(tc.pipe);
                    e.setBuffer(sc.x, 0, 0);
                    e.setBuffer(tc.dst, 0, 1);
                    e.setBytes(std.mem.asBytes(&ta), 2);
                    e.dispatchGroups(mtl.Size.of((@as(usize, H) + 255) / 256, sc.rows, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();
                    break;
                }
            }
        }
    }

    if (end_layer == g.layers.len) {
        switch (mode) {
            .none => {},
            .hidden_only => {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
            },
            .all => {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
                linearProjRows(k, g, sc, e, sc.ref("xin"), g.lm_head, sc.ref("logits"), sc.rows, H, c.vocab, H, c.vocab, false);
                e.barrier();
                const all_sampled = sample_spans.len == 1 and sample_spans[0].first == 0 and sample_spans[0].count == sc.rows and k.sample_full != null;
                if (all_sampled) {
                    k.sampleFull(e, sc.ref("logits"), sc.ref("sample_seeds"), sc.ref("sample_pos"), sc.ref("sample_cfg"), sc.ref("sample_kcap"), sc.ref("tokens"), sc.rows, c.vocab);
                } else {
                    k.greedy(e, sc.ref("logits"), sc.ref("tokens"), sc.rows, c.vocab);
                    if (sample_spans.len > 0 and k.sample_full != null) {
                        e.barrier();
                        for (sample_spans) |sp| {
                            if (sp.count == 0) continue;
                            k.sampleFull(
                                e,
                                sc.ref("logits").at(@as(usize, sp.first) * c.vocab * 2),
                                sc.ref("sample_seeds").at(@as(usize, sp.first) * 8),
                                sc.ref("sample_pos").at(@as(usize, sp.first) * 4),
                                sc.ref("sample_cfg").at(@as(usize, sp.first) * 16),
                                sc.ref("sample_kcap").at(@as(usize, sp.first) * 4),
                                sc.ref("tokens").at(@as(usize, sp.first) * 4),
                                sp.count,
                                c.vocab,
                            );
                        }
                    }
                }
            },
            .last => {
                const last_off = @as(usize, sc.rows - 1) * H * 2;
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x").at(last_off), sc.ref("delta").at(last_off), .{ .buf = g.final_norm }, sc.ref("xin"), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x").at(last_off), .{ .buf = g.final_norm }, sc.ref("xin"), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
                linearProjRows(k, g, sc, e, sc.ref("xin"), g.lm_head, sc.ref("logits"), 1, H, c.vocab, H, c.vocab, false);
                e.barrier();
                k.greedy(e, sc.ref("logits"), sc.ref("tokens"), 1, c.vocab);
            },
            .last_and_hidden => {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
                const last_off = @as(usize, sc.rows - 1) * H * 2;
                linearProjRows(k, g, sc, e, sc.ref("xin").at(last_off), g.lm_head, sc.ref("logits"), 1, H, c.vocab, H, c.vocab, false);
                e.barrier();
                k.greedy(e, sc.ref("logits"), sc.ref("tokens"), 1, c.vocab);
            },
        }
    }
    e.end();
}

/// Encode the entire Ling forward pass into `cb` with configurable logits mode.
pub fn encodeWithMode(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, mode: LogitsMode) void {
    encodeRange(k, g, sc, st, cb, 0, g.layers.len, mode);
}

/// Encode the entire Ling forward pass (embed -> L layers -> final norm -> lm_head -> argmax) into `cb`.
pub fn encode(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer) void {
    encodeWithMode(k, g, sc, st, cb, .all);
}

/// Measure exact per-stage Metal GPU timings (projected to full 72L model) for R=1 and R=8.
pub fn profileBreakdown(
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *Scratch,
    st: *State,
    toks: []const u32,
) !void {
    const c = &g.c;
    const H = c.hidden;
    const W = c.kda_heads * c.kda_dim;
    const kda_li: usize = 8; // L08: KDA + EXL3 3bpw-mcg core MoE (56 of 68 layers on 3bpw-mcg-sw4)
    const mla_li: usize = 7; // L07: MLA + EXL3 4bpw-mcg MoE
    const n_kda: f64 = @floatFromInt(c.countKind(.kda));
    const n_mla: f64 = @floatFromInt(c.countKind(.mla));
    const n_moe: f64 = @floatFromInt(g.layers.len - c.dense_layers);
    const n_dense: f64 = @floatFromInt(c.dense_layers);

    const Timer = struct {
        fn run(q: mtl.Queue, ctx: anytype, comptime body: anytype) f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            var best: f64 = std.math.inf(f64);
            for (0..8) |it| {
                const cb = q.commandBuffer();
                const e = cb.compute(.concurrent);
                body(ctx, e);
                e.end();
                cb.commit();
                cb.wait();
                const ms = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                if (it >= 3 and ms < best) best = ms;
            }
            return best;
        }
    };

    for ([_]u32{ 1, 4, 8 }) |rows_n| {
        if (rows_n > toks.len) continue;
        st.reset(0);
        try sc.load(st, &.{.{ .slot = 0, .rows = rows_n, .commit = false }}, toks[0..rows_n]);
        // Run one full forward so router picks & hidden states are realistic!
        {
            const cb = queue.commandBuffer();
            encodeRangeFull(k, g, sc, st, cb, 0, g.layers.len, .all, null, null, &.{});
            cb.commit();
            cb.wait();
        }
        // Re-populate sc.xin + router picks for L04 by running L0..L3 + L4 attn + router
        {
            const cb = queue.commandBuffer();
            encodeRangeFull(k, g, sc, st, cb, 0, kda_li, .none, null, null, &.{});
            cb.commit();
            cb.wait();
        }

        const Ctx = struct {
            k: *const kernels.Kernels,
            g: *const Graph,
            sc: *const Scratch,
            st: *const State,
            rows_n: u32,
            kda_li: usize,
            mla_li: usize,
        };
        const ctx = Ctx{ .k = k, .g = g, .sc = sc, .st = st, .rows_n = rows_n, .kda_li = kda_li, .mla_li = mla_li };

        const kda_in = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.qkv, x.sc.ref("proj"), x.rows_n, h, 3 * w, h, 3 * w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.f, x.sc.ref("f"), x.rows_n, h, w, h, w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.b, x.sc.ref("braw"), x.rows_n, h, x.g.c.kda_heads, h, x.g.c.kda_heads, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.g, x.sc.ref("g2"), x.rows_n, h, w, h, w, false);
            }
        }.f);

        const kda_scan = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const ka = kernels.KdaArgs{
                    .heads = x.g.c.kda_heads,
                    .head0 = 0,
                    .proj_stride = 3 * w,
                    .gate_stride = w,
                    .out_stride = w,
                    .log_rows = x.st.limits.log_rows,
                    .lower_bound = x.g.c.lower_bound,
                    .eps = x.g.c.eps,
                };
                x.k.kdaDecodeVsplit(e, x.sc.ref("proj"), x.sc.ref("f"), x.sc.ref("braw"), x.sc.ref("g2"), x.sc.ref("y"), x.sc.ref("kseg"), x.sc.exl3_sc, x.rows_n, 1, x.st.kdaState(@intCast(x.kda_li)), a.ptrs, ka);
            }
        }.f);

        const kda_o = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("y"), a.o, x.sc.ref("delta"), x.rows_n, w, h, w, h, false);
            }
        }.f);

        const add_norm = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.kda_li];
                const h = x.g.c.hidden;
                x.k.addRmsNorm(e, x.sc.ref("x"), x.sc.ref("delta"), .{ .buf = l.post_norm }, x.sc.ref("xin"), x.rows_n, .{ .D = h, .x_stride = h, .y_stride = h, .eps = x.g.c.eps });
            }
        }.f);

        const router_sh = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), m.router, x.sc.ref("rlogits"), x.rows_n, h, x.g.c.experts, h, x.g.c.experts, true);
                if (m.shared) |sh| guSwigluRows(x.k, e, x.sc.ref("xin"), sh.gate, sh.up, x.sc.ref("dact"), x.rows_n, h, x.g.c.shared_inter, lim.shared);
                e.barrier();
                const bias_ref: Ref = .{ .buf = m.bias orelse x.g.zero_bias };
                x.k.routeLing(e, x.sc.ref("rlogits"), bias_ref, x.sc.ref("tids"), x.sc.ref("tw"), .{
                    .rows = @intCast(x.rows_n),
                    .ne = @intCast(x.g.c.experts),
                    .topk = @intCast(x.g.c.topk),
                    .ng = @intCast(x.g.c.n_group),
                    .keep = @intCast(x.g.c.topk_group),
                    .scale = x.g.c.routed_scale,
                });
            }
        }.f);

        const exl3_prep = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                x.k.exl3MoePrep(e, x.sc.ref("xin"), ex.slab, .{ .buf = ex.gate }, .{ .buf = ex.up }, ex.nax_cb, x.sc.ref("tids"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const exl3_body = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                if (m.shared) |sh| linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), sh.down, x.sc.ref("sh"), x.rows_n, x.g.c.shared_inter, x.g.c.hidden, x.g.c.shared_inter, x.g.c.hidden, false);
                x.k.exl3MoeBody(e, x.sc.ref("xin"), .{ .buf = ex.gate }, .{ .buf = ex.up }, .{ .buf = ex.down }, ex.nax_cb, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("sh"), x.sc.ref("delta"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const exl3_gu = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const sc_ex = x.sc.exl3ScratchRows(&x.g.c, x.rows_n);
                const pairs = x.rows_n * x.g.c.topk;
                const nargs = kernels.NaxArgs{ .rows = x.rows_n, .hidden = x.g.c.hidden, .num_experts = x.g.c.experts, .top_k = x.g.c.topk, .moe_inter = x.g.c.moe_inter, .use_buckets = @intFromBool(x.rows_n > 1) };
                const mi: usize = if (x.rows_n == 1) 0 else if (x.rows_n <= 8) 1 else 2;
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                e.setPipeline(x.k.nax.?.gu[@as(usize, ex.nax_cb - 1)][mi]);
                e.setBuffer(sc_ex.xrg.buf, sc_ex.xrg.off, 0);
                e.setBuffer(sc_ex.xru.buf, sc_ex.xru.off, 1);
                e.setBuffer(ex.gate, 0, 2);
                e.setBuffer(ex.up, 0, 3);
                e.setBuffer(x.sc.tids, 0, 4);
                e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 5);
                e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 6);
                e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 7);
                e.setBuffer(sc_ex.sg.buf, sc_ex.sg.off, 8);
                e.setBuffer(sc_ex.su.buf, sc_ex.su.off, 9);
                e.setBytes(std.mem.asBytes(&nargs), 10);
                e.dispatchGroups(mtl.Size.of(x.g.c.moe_inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
            }
        }.f);

        const exl3_dn = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const sc_ex = x.sc.exl3ScratchRows(&x.g.c, x.rows_n);
                const pairs = x.rows_n * x.g.c.topk;
                const nargs = kernels.NaxArgs{ .rows = x.rows_n, .hidden = x.g.c.hidden, .num_experts = x.g.c.experts, .top_k = x.g.c.topk, .moe_inter = x.g.c.moe_inter, .use_buckets = @intFromBool(x.rows_n > 1) };
                const mi: usize = if (x.rows_n == 1) 0 else if (x.rows_n <= 8) 1 else 2;
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                e.setPipeline(x.k.nax.?.down[@as(usize, ex.nax_cb - 1)][mi]);
                e.setBuffer(sc_ex.act.buf, sc_ex.act.off, 0);
                e.setBuffer(ex.down, 0, 1);
                e.setBuffer(x.sc.tids, 0, 2);
                e.setBuffer(sc_ex.buckets.buf, sc_ex.buckets.off, 3);
                e.setBuffer(sc_ex.bpairs.buf, sc_ex.bpairs.off, 4);
                e.setBuffer(sc_ex.bcount.buf, sc_ex.bcount.off, 5);
                e.setBuffer(sc_ex.sd.buf, sc_ex.sd.off, 6);
                e.setBytes(std.mem.asBytes(&nargs), 7);
                e.dispatchGroups(mtl.Size.of(x.g.c.hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
            }
        }.f);

        const mla_full = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.mla_li];
                encodeLayer(x.k, x.g, x.sc, x.st, e, @intCast(x.mla_li), l, null, x.st.mlaCache(@intCast(x.mla_li)), x.rows_n, 1, x.sc.ref("mrows"), x.sc.ref("angles"));
            }
        }.f);

        const dense_full = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                const d = &x.g.layers[0].mlp.dense;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(0);
                guSwigluRows(x.k, e, x.sc.ref("xin"), d.gate, d.up, x.sc.ref("dact"), x.rows_n, h, x.g.c.dense_inter, lim.dense);
                e.barrier();
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), d.down, x.sc.ref("delta"), x.rows_n, x.g.c.dense_inter, h, x.g.c.dense_inter, h, false);
            }
        }.f);

        const lm_head_ms = Timer.run(queue, ctx, struct {
            fn f(x: Ctx, e: mtl.ComputeEncoder) void {
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), x.g.lm_head, x.sc.ref("logits"), x.rows_n, x.g.c.hidden, x.g.c.vocab, x.g.c.hidden, x.g.c.vocab, false);
                e.barrier();
                x.k.greedy(e, x.sc.ref("logits"), x.sc.ref("tokens"), x.rows_n, x.g.c.vocab);
            }
        }.f);

        const bcount_val = sc.exl3ScratchRows(c, rows_n).bcount.buf.slice(u32, (sc.exl3ScratchRows(c, rows_n).bcount.off + 4) / 4)[sc.exl3ScratchRows(c, rows_n).bcount.off / 4];
        const mla_attn_est = @max(0.0, mla_full - (add_norm + router_sh + exl3_prep + exl3_body));
        const exl3_glue = @max(0.0, exl3_body - exl3_gu - exl3_dn);
        std.log.info(
            "PROFILE R={d} (buckets={d}/{d}): kda_in={d:.2}ms ({d:.1}us) kda_scan={d:.2}ms ({d:.1}us) kda_o={d:.2}ms ({d:.1}us) mla_attn={d:.2}ms dense={d:.2}ms addnorm={d:.2}ms rtr_sh={d:.2}ms exl3_prep={d:.2}ms exl3_gu={d:.2}ms exl3_dn={d:.2}ms exl3_glue={d:.2}ms lm_head={d:.2}ms | sum={d:.2}ms",
            .{
                rows_n,
                if (rows_n > 1) bcount_val else c.topk,
                rows_n * c.topk,
                kda_in * n_kda,
                kda_in * 1000.0,
                kda_scan * n_kda,
                kda_scan * 1000.0,
                kda_o * n_kda,
                kda_o * 1000.0,
                mla_attn_est * n_mla,
                dense_full * n_dense,
                add_norm * @as(f64, @floatFromInt(g.layers.len * 2)),
                router_sh * n_moe,
                exl3_prep * n_moe,
                exl3_gu * n_moe,
                exl3_dn * n_moe,
                exl3_glue * n_moe,
                lm_head_ms,
                kda_in * n_kda + kda_scan * n_kda + kda_o * n_kda + mla_attn_est * n_mla + dense_full * n_dense + add_norm * @as(f64, @floatFromInt(g.layers.len * 2)) + router_sh * n_moe + exl3_prep * n_moe + exl3_body * n_moe + lm_head_ms,
            },
        );
        _ = H;
        _ = W;
    }
    // Prefill breakdown at R=4096, 8192, 16384 (up to sc.rows_max).
    const PTimer = struct {
        fn run(q: mtl.Queue, ctx: anytype, comptime body: anytype) f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            var best: f64 = std.math.inf(f64);
            for (0..4) |it| {
                const cb = q.commandBuffer();
                const e = cb.compute(.concurrent);
                body(ctx, e);
                e.end();
                cb.commit();
                cb.wait();
                const ms = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                if (it >= 1 and ms < best) best = ms;
            }
            return best;
        }
    };
    for ([_]u32{ 4096, 8192, 16384 }) |prows| {
        if (prows > sc.rows_max) continue;
        var ptoks = std.heap.page_allocator.alloc(u32, prows) catch continue;
        defer std.heap.page_allocator.free(ptoks);
        for (0..prows) |i| ptoks[i] = toks[i % toks.len];
        st.reset(0);
        sc.load(st, &.{.{ .slot = 0, .rows = prows, .commit = true }}, ptoks) catch |err| {
            std.log.warn("PREFILL PROFILE R={d} sc.load failed: {any}", .{ prows, err });
            continue;
        };
        // Run L0..L8 once to populate realistic hidden states & router picks for L08.
        {
            const cb = queue.commandBuffer();
            encodeRangeFull(k, g, sc, st, cb, 0, kda_li, .none, null, null, &.{});
            cb.commit();
            cb.wait();
        }
        _ = PTimer;
        const Ptx = struct {
            k: *const kernels.Kernels,
            g: *const Graph,
            sc: *const Scratch,
            st: *const State,
            rows_n: u32,
            kda_li: usize,
            mla_li: usize,
        };
        const ptx = Ptx{ .k = k, .g = g, .sc = sc, .st = st, .rows_n = prows, .kda_li = kda_li, .mla_li = mla_li };

        const p_kda_in = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.qkv, x.sc.ref("proj"), x.rows_n, h, 3 * w, h, 3 * w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.f, x.sc.ref("f"), x.rows_n, h, w, h, w, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.b, x.sc.ref("braw"), x.rows_n, h, x.g.c.kda_heads, h, x.g.c.kda_heads, false);
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), a.g, x.sc.ref("g2"), x.rows_n, h, w, h, w, false);
            }
        }.f);

        const p_kda_chunk = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const ka = kernels.KdaArgs{
                    .heads = x.g.c.kda_heads,
                    .head0 = 0,
                    .proj_stride = 3 * w,
                    .gate_stride = w,
                    .out_stride = w,
                    .log_rows = x.st.limits.log_rows,
                    .lower_bound = x.g.c.lower_bound,
                    .eps = x.g.c.eps,
                };
                x.k.kdaPrefillChunkNax(e, x.sc.ref("proj"), x.sc.ref("f"), x.sc.ref("braw"), x.sc.ref("g2"), x.sc.ref("y"), x.sc.ref("kseg"), x.sc.exl3_sc, x.rows_n, x.st.kdaState(@intCast(x.kda_li)), a.ptrs, ka);
            }
        }.f);

        const p_kda_prep = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const lay = kernels.Kernels.kdaChunkLayout(x.rows_n, x.g.c.kda_heads);
                var ca = lay.args_base;
                ca.head0 = 0;
                ca.proj_stride = 3 * w;
                ca.gate_stride = w;
                ca.out_stride = w;
                ca.lower_bound = x.g.c.lower_bound;
                ca.eps = x.g.c.eps;
                const scr = Ref{ .buf = x.sc.exl3_sc, .off = 0 };
                e.setPipeline(x.k.kda_chunk_prep.?);
                e.setBuffer(x.sc.ref("proj").buf, x.sc.ref("proj").off, 0);
                e.setBuffer(x.sc.ref("f").buf, x.sc.ref("f").off, 1);
                e.setBuffer(x.sc.ref("braw").buf, x.sc.ref("braw").off, 2);
                e.setBuffer(x.sc.ref("kseg").buf, x.sc.ref("kseg").off, 3);
                e.setBuffer(scr.buf, scr.off, 4);
                const s = x.st.kdaState(@intCast(x.kda_li));
                e.setBytes(std.mem.asBytes(&s), 5);
                e.setBytes(std.mem.asBytes(&a.ptrs), 6);
                e.setBytes(std.mem.asBytes(&ca), 7);
                e.dispatchGroups(mtl.Size.of(x.g.c.kda_heads, ca.nc, 1), mtl.Size.of(128, 1, 1));
            }
        }.f);

        const p_kda_wy = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const lay = kernels.Kernels.kdaChunkLayout(x.rows_n, x.g.c.kda_heads);
                var ca = lay.args_base;
                ca.head0 = 0;
                ca.proj_stride = 3 * w;
                ca.gate_stride = w;
                ca.out_stride = w;
                ca.lower_bound = x.g.c.lower_bound;
                ca.eps = x.g.c.eps;
                e.setPipeline(x.k.kda_chunk_wy.?);
                e.setBuffer(x.sc.exl3_sc, 0, 0);
                e.setBytes(std.mem.asBytes(&ca), 1);
                e.dispatchGroups(mtl.Size.of(x.g.c.kda_heads, (ca.nc + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            }
        }.f);

        const p_kda_recur = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                const lay = kernels.Kernels.kdaChunkLayout(x.rows_n, x.g.c.kda_heads);
                var ca = lay.args_base;
                ca.head0 = 0;
                ca.proj_stride = 3 * w;
                ca.gate_stride = w;
                ca.out_stride = w;
                ca.lower_bound = x.g.c.lower_bound;
                ca.eps = x.g.c.eps;
                const s = x.st.kdaState(@intCast(x.kda_li));
                e.setPipeline(x.k.kda_chunk_recur.?);
                e.setBuffer(x.sc.exl3_sc, 0, 0);
                e.setBuffer(x.sc.ref("kseg").buf, x.sc.ref("kseg").off, 1);
                e.setBytes(std.mem.asBytes(&s), 2);
                e.setBytes(std.mem.asBytes(&ca), 3);
                e.dispatchGroups(mtl.Size.of(8, x.g.c.kda_heads, 1), mtl.Size.of(64, 1, 1));
            }
        }.f);

        const p_kda_o = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const a = &x.g.layers[x.kda_li].attn.kda;
                const h = x.g.c.hidden;
                const w = x.g.c.kda_heads * x.g.c.kda_dim;
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("y"), a.o, x.sc.ref("delta"), x.rows_n, w, h, w, h, false);
            }
        }.f);

        const p_add_norm = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.kda_li];
                const h = x.g.c.hidden;
                x.k.addRmsNorm(e, x.sc.ref("x"), x.sc.ref("delta"), .{ .buf = l.post_norm }, x.sc.ref("xin"), x.rows_n, .{ .D = h, .x_stride = h, .y_stride = h, .eps = x.g.c.eps });
            }
        }.f);

        const p_rtr_sh = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("xin"), m.router, x.sc.ref("rlogits"), x.rows_n, h, x.g.c.experts, h, x.g.c.experts, true);
                if (m.shared) |sh| x.k.bf16NaxGuSwiglu(e, x.sc.ref("xin"), .{ .buf = sh.gate.bf16 }, .{ .buf = sh.up.bf16 }, x.sc.ref("dact"), .{ .rows = x.rows_n, .n = x.g.c.shared_inter, .k = h, .ldy = x.g.c.shared_inter, .limit = lim.shared });
                e.barrier();
                const bias_ref: Ref = .{ .buf = m.bias orelse x.g.zero_bias };
                x.k.routeLing(e, x.sc.ref("rlogits"), bias_ref, x.sc.ref("tids"), x.sc.ref("tw"), .{
                    .rows = @intCast(x.rows_n),
                    .ne = @intCast(x.g.c.experts),
                    .topk = @intCast(x.g.c.topk),
                    .ng = @intCast(x.g.c.n_group),
                    .keep = @intCast(x.g.c.topk_group),
                    .scale = x.g.c.routed_scale,
                });
            }
        }.f);

        const p_exl3_prep = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                x.k.exl3MoePrep(e, x.sc.ref("xin"), ex.slab, .{ .buf = ex.gate }, .{ .buf = ex.up }, ex.nax_cb, x.sc.ref("tids"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const p_exl3_body = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[x.kda_li].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(@intCast(x.kda_li));
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                if (m.shared) |sh| linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), sh.down, x.sc.ref("sh"), x.rows_n, x.g.c.shared_inter, x.g.c.hidden, x.g.c.shared_inter, x.g.c.hidden, false);
                x.k.exl3MoeBody(e, x.sc.ref("xin"), .{ .buf = ex.gate }, .{ .buf = ex.up }, .{ .buf = ex.down }, ex.nax_cb, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("sh"), x.sc.ref("delta"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const p_exl3_body4 = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const m = &x.g.layers[4].mlp.moe;
                const ex = m.routed.exl3;
                const lim = x.g.c.layerLimits(4);
                e.useResource(ex.slab, mtl.ResourceUsage.read);
                if (m.shared) |sh| linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), sh.down, x.sc.ref("sh"), x.rows_n, x.g.c.shared_inter, x.g.c.hidden, x.g.c.shared_inter, x.g.c.hidden, false);
                x.k.exl3MoeBody(e, x.sc.ref("xin"), .{ .buf = ex.gate }, .{ .buf = ex.up }, .{ .buf = ex.down }, ex.nax_cb, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("sh"), x.sc.ref("delta"), x.sc.exl3ScratchRows(&x.g.c, x.rows_n), x.rows_n, x.g.c.hidden, x.g.c.moe_inter, x.g.c.experts, x.g.c.topk, m.shared != null, lim.routed);
            }
        }.f);

        const p_dense = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const d = &x.g.layers[0].mlp.dense;
                const h = x.g.c.hidden;
                const lim = x.g.c.layerLimits(0);
                x.k.bf16NaxGuSwiglu(e, x.sc.ref("xin"), .{ .buf = d.gate.bf16 }, .{ .buf = d.up.bf16 }, x.sc.ref("dact"), .{ .rows = x.rows_n, .n = x.g.c.dense_inter, .k = h, .ldy = x.g.c.dense_inter, .limit = lim.dense });
                e.barrier();
                linearProjRows(x.k, x.g, x.sc, e, x.sc.ref("dact"), d.down, x.sc.ref("delta"), x.rows_n, x.g.c.dense_inter, h, x.g.c.dense_inter, h, false);
            }
        }.f);

        const p_mla_full = Timer.run(queue, ptx, struct {
            fn f(x: Ptx, e: mtl.ComputeEncoder) void {
                const l = &x.g.layers[x.mla_li];
                encodeLayer(x.k, x.g, x.sc, x.st, e, @intCast(x.mla_li), l, null, x.st.mlaCache(@intCast(x.mla_li)), x.rows_n, 1, x.sc.ref("mrows"), x.sc.ref("angles"));
            }
        }.f);

        const p_mla_attn = @max(0.0, p_mla_full - (p_add_norm + p_rtr_sh + p_exl3_prep + p_exl3_body4));
        const p_exl3_tot = p_exl3_body * 56.0 + p_exl3_body4 * 12.0;
        const p_sum = p_kda_in * n_kda + p_kda_chunk * n_kda + p_kda_o * n_kda + p_mla_attn * n_mla + p_dense * n_dense + p_add_norm * @as(f64, @floatFromInt(g.layers.len * 2)) + p_rtr_sh * n_moe + p_exl3_prep * n_moe + p_exl3_tot;
        std.log.info(
            "PREFILL PROFILE R={d}: kda_in={d:.1}ms kda_chunk={d:.1}ms (prep={d:.1} wy={d:.1} recur={d:.1}) kda_o={d:.1}ms mla_attn={d:.1}ms dense={d:.1}ms addnorm={d:.1}ms rtr_sh={d:.1}ms exl3_prep={d:.1}ms exl3_body={d:.1}ms (3bpw={d:.2}ms/L 4bpw={d:.2}ms/L) | sum={d:.1}ms ({d:.1} tok/s)",
            .{
                prows,
                p_kda_in * n_kda,
                p_kda_chunk * n_kda,
                p_kda_prep * n_kda,
                p_kda_wy * n_kda,
                p_kda_recur * n_kda,
                p_kda_o * n_kda,
                p_mla_attn * n_mla,
                p_dense * n_dense,
                p_add_norm * @as(f64, @floatFromInt(g.layers.len * 2)),
                p_rtr_sh * n_moe,
                p_exl3_prep * n_moe,
                p_exl3_tot,
                p_exl3_body,
                p_exl3_body4,
                p_sum,
                @as(f64, @floatFromInt(prows)) * 1000.0 / p_sum,
            },
        );
    }
    st.reset(0);
}
