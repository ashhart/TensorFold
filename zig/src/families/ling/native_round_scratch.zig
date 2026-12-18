//! Scratch buffers, MRoPE angle packing, and vision span helpers for Ling native rounds.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const kernels = @import("native_kernels.zig");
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
pub const DfTapArgs = extern struct { rows: u32, hidden: u32, streams: u32, taps: u32, at: u32, mode: u32 };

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

/// Write Ling-3.2-flash MRoPE angles for one row: mrope_section=[8, 12, 12] (H+W 0..23, T 24..31).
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
            // Pre-fault shared scratch pages at startup so the first 4K prefill avoids macOS zero-page faults.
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
