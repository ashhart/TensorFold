//! Hy4-flash's weights on one rank of `world` (partition.zig): projection shares packed for the lane, experts sliced.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const engram_hash = @import("engram_hash.zig");
const names = @import("../fp8_weights.zig");
const partition = @import("partition.zig");
const exl3_mod = @import("exl3.zig");
const fitq2_mod = @import("fitq2.zig");

const Config = config.Config;
const Share = partition.Share;
const DeviceBuffer = cuda.DeviceBuffer;
const fp8 = cuda.fp8;
const qmmf = cuda.qmmf;
const bfr = core.bf16_round;

/// One rank of a tensor-parallel group: world 1, 2 or 4.
pub const Rank = struct { rank: usize = 0, world: usize = 1 };

/// A projection's share as the lane reads it: bf16 tiles, or e4m3 tiles with fp32 scale tiles (cuda/fp8.zig).
pub const Packed = struct {
    mode: qmmf.Mode,
    codes: []u8,
    scales: []f32 = &.{},
    n: usize,
    k: usize,

    pub fn deinit(p: *Packed, gpa: std.mem.Allocator) void {
        gpa.free(p.codes);
        gpa.free(p.scales);
        p.* = undefined;
    }
};

/// Rows `rows` of a stored projection; parts stack by rows into one packed projection.
pub const Part = struct { p: names.Proj, rows: Share };

fn inputs(p: names.Proj) usize {
    return p.cols();
}

/// A stored scale_inv (bf16 or fp32) widened to fp32: exact.
fn widened(gpa: std.mem.Allocator, t: core.checkpoint.Tensor) ![]f32 {
    const out = try gpa.alloc(f32, t.numel());
    errdefer gpa.free(out);
    try core.quant.fp8.widen(t, out, true);
    return out;
}

/// `parts` stacked by rows, inputs `cols` (whole 64-value groups); MLX affine g64 packs directly into per-64 `fp8g`.
pub fn pack(gpa: std.mem.Allocator, parts: []const Part, cols: Share) !Packed {
    if (parts.len == 0) return error.UnexpectedTensor;
    const tag = std.meta.activeTag(parts[0].p);
    const width = inputs(parts[0].p);
    var n: usize = 0;
    for (parts) |q| {
        if (std.meta.activeTag(q.p) != tag or inputs(q.p) != width) return error.UnexpectedTensor;
        if (q.rows.len == 0 or q.rows.lo + q.rows.len > q.p.rows()) return error.SplitOutOfRange;
        if (tag == .fp8 and parts.len > 1 and q.rows.len % 64 != 0) return error.SplitNotOnBlocks; // scale tiles hold 64 rows
        n += q.rows.len;
    }
    if (cols.len == 0 or cols.lo + cols.len > width or cols.lo % qmmf.group != 0 or cols.len % qmmf.group != 0) return error.SplitNotOnBlocks;
    const k = cols.len;
    const npad = fp8.padded(n);
    if (tag == .affine) {
        const kg = k / fp8.group;
        const g0 = cols.lo / fp8.group;
        const raw_codes = try gpa.alloc(u8, n * k);
        defer gpa.free(raw_codes);
        const scales = try gpa.alloc(f32, npad * kg);
        errdefer gpa.free(scales);
        @memset(scales, 1.0);
        var vals: [64]f32 = undefined;
        var at: usize = 0;
        for (parts) |q| {
            const aff = q.p.affine;
            if (aff.group != 64) return error.UnsupportedQuantization;
            const ng_all = aff.scales.dim(1);
            const row_w_bytes = aff.words.dim(1) * 4;
            for (q.rows.lo..q.rows.lo + q.rows.len) |r| {
                const w_row = aff.words.bytes[r * row_w_bytes ..][0..row_w_bytes];
                for (0..kg) |gi| {
                    const sg = r * ng_all + g0 + gi;
                    const s16 = std.mem.readInt(u16, aff.scales.bytes[sg * 2 ..][0..2], .little);
                    const b16 = std.mem.readInt(u16, aff.biases.bytes[sg * 2 ..][0..2], .little);
                    names.unpackAffineGroup(w_row, aff.bits, (g0 + gi) * 64, 64, s16, b16, &vals);
                    names.affineGroupToFp8(&vals, raw_codes[at * k + gi * 64 ..][0..64], &scales[(at / 64 * kg + gi) * 64 + (at % 64)]);
                }
                at += 1;
            }
        }
        const codes = try gpa.alloc(u8, npad * k);
        errdefer gpa.free(codes);
        fp8.packCodes(codes, raw_codes, n, k);
        return .{ .mode = .fp8g, .codes = codes, .scales = scales, .n = n, .k = k };
    }
    const mode: qmmf.Mode = if (tag == .bf16) .bf16 else .fp8g;
    const elem: usize = if (mode == .bf16) 2 else 1;
    const rows = try gpa.alloc(u8, n * k * elem);
    defer gpa.free(rows);
    var at: usize = 0;
    for (parts) |q| {
        const bytes = switch (q.p) {
            .bf16 => |t| t.bytes,
            .fp8 => |f| f.weight.bytes,
            .affine => unreachable,
        };
        for (q.rows.lo..q.rows.lo + q.rows.len) |r| {
            @memcpy(rows[at * k * elem ..][0 .. k * elem], bytes[(r * width + cols.lo) * elem ..][0 .. k * elem]);
            at += 1;
        }
    }
    const codes = try gpa.alloc(u8, npad * k * elem);
    errdefer gpa.free(codes);
    if (mode == .bf16) {
        qmmf.packBf16(@alignCast(std.mem.bytesAsSlice(u16, codes)), @alignCast(std.mem.bytesAsSlice(u16, rows)), n, k);
        return .{ .mode = .bf16, .codes = codes, .n = n, .k = k };
    }
    fp8.packCodes(codes, rows, n, k);
    const kg = k / fp8.group;
    const scales = try gpa.alloc(f32, npad * kg);
    errdefer gpa.free(scales);
    @memset(scales, 1.0);
    var row: usize = 0;
    for (parts) |q| {
        const f = q.p.fp8;
        const inv = try widened(gpa, f.scale_inv);
        defer gpa.free(inv);
        const one = if (parts.len == 1) scales else try gpa.alloc(f32, fp8.padded(q.rows.len) * kg);
        defer if (parts.len > 1) gpa.free(one);
        fp8.packScalesAt(one, inv, f.weight.dim(0), f.weight.dim(1), q.rows.lo, cols.lo, q.rows.len, k);
        if (parts.len > 1) {
            const tiles = q.rows.len / 64; // a part's own tiles, past its padding
            @memcpy(scales[(row / 64) * kg * 64 ..][0 .. tiles * kg * 64], one[0 .. tiles * kg * 64]);
        }
        row += q.rows.len;
    }
    return .{ .mode = .fp8g, .codes = codes, .scales = scales, .n = n, .k = k };
}

/// A rank's dense FFN or shared expert: gate then up rows, down's inputs; NVFP4: `up` apart (own global scale).
pub const Ffn = struct { gate_up: qmmf.Weight, up: ?qmmf.Weight = null, down: qmmf.Weight, width: usize };

pub const Moe = struct {
    router: u64, // bf16 [experts, hidden] as stored
    router_q: qmmf.Weight, // router packed for the bf16 tensor-core lane (prefill widths)
    bias: u64, // fp32 [experts] (e_score_correction_bias)
    down_shared: qmmf.Weight, // stacked [latent_down, shared.gate, shared.up] [latent + 2*sw, hidden] bf16 (R >= 2)
    down_shared_part: ?qmmf.Weight = null, // stacked [this rank's latent_down rows (latent / ld_shards), shared.gate, shared.up] bf16 (R <= 64)
    ld_shards: usize = 1, // ranks `down_shared_part`'s latent_down rows are split over; 1 when unsharded
    latent_up: qmmf.Weight, // routed_expert_up_proj [hidden, latent], replicated: it takes a rank's partial sums
    experts: cuda.experts.Layer, // fp8g, each expert's share of its intermediate width
    shared_down: qmmf.Weight, // shared.down [hidden, sw] bf16
    shared_width: usize,
    // an NVFP4 build: the shared expert's gate and up [sw, hidden] on their own, `down_shared` latent_down alone
    shared_gate: ?qmmf.Weight = null,
    shared_up: ?qmmf.Weight = null,
    // expert-parallel EXL3 or FITQ 2.0 routed experts (TP=1/2/4)
    exl3: ?exl3_mod.Layer = null,
    fitq2: ?fitq2_mod.Layer = null,
};

/// One layer's MLP on one rank: the norm before it, its body, and the norm after the all-reduce.
pub const Mlp = struct {
    norm: u64, // post_attention_layernorm, bf16 [hidden]
    post_norm: u64, // post_fc2_norm (dense) or combine_output_norm (MoE), fp32 [hidden]
    post_norm_bf16: u64, // same post_norm in bf16 [hidden] for fused hy4_ihc boundary
    body: union(enum) { dense: Ffn, moe: Moe },
};

/// One Engram layer's weights on one rank: its head norms, value + 4 key column shares, rank-0 biases, and gate norms.
pub const Engram = struct {
    slot: usize,
    part: partition.Engram,
    map: []const u8, // lookup_table int32 [120,818], kept on host for n-gram hashing
    head_norms: u64, // bf16 [16, 96], rank's part.heads tiled to 16 heads for tf_hy4_engram_lookup
    proj: qmmf.Weight, // bf16 [5 * hidden, part.cols.len]: value_proj, then key_projs[0..4]
    bias: ?u64, // bf16 [5 * hidden] on rank 0, null on peers
    norm_keys: u64, // bf16 [4, hidden]
    norm_queries: u64, // bf16 [4, hidden]
    pre_gamma: u64, // bf16 [hidden]
    stream_scales: u64, // bf16 [4, hidden]
};

const host_exp = @import("host_experts.zig");
const bf16At = host_exp.bf16At;
pub const HostExperts = host_exp.HostExperts;
pub const hostExperts = host_exp.hostExperts;
pub const HostBf16Experts = host_exp.HostBf16Experts;
pub const hostBf16Experts = host_exp.hostBf16Experts;

/// Device copies a rank's layers point into; freed together.
pub const Weights = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    host_bufs: std.ArrayList([]u8) = .empty,
    bytes: usize = 0,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver) Weights {
        return .{ .gpa = gpa, .d = d };
    }

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        for (w.host_bufs.items) |hb| w.gpa.free(hb);
        w.host_bufs.deinit(w.gpa);
        w.* = undefined;
    }

    fn stackTensors(w: *Weights, ts: []const core.checkpoint.Tensor) !u64 {
        var total: usize = 0;
        for (ts) |t| total += t.bytes.len;
        const buf = try w.gpa.alloc(u8, total);
        defer w.gpa.free(buf);
        var at: usize = 0;
        for (ts) |t| {
            @memcpy(buf[at..][0..t.bytes.len], t.bytes);
            at += t.bytes.len;
        }
        return w.upload(buf);
    }

    pub fn upload(w: *Weights, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(w.d, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.ptr;
    }

    /// A packed projection on the device as the lane's weight view.
    pub fn weight(w: *Weights, p: Packed) !qmmf.Weight {
        const codes = try w.upload(p.codes);
        if (p.mode == .bf16) return cuda.modelopt.bf16Weight(codes, p.n, p.k);
        return fp8.weight(codes, try w.upload(std.mem.sliceAsBytes(p.scales)), p.n, p.k);
    }

    /// `parts` stacked by rows and inputs `cols`, packed and uploaded.
    pub fn proj(w: *Weights, parts: []const Part, cols: Share) !qmmf.Weight {
        var p = try pack(w.gpa, parts, cols);
        defer p.deinit(w.gpa);
        return w.weight(p);
    }

    /// Horizontally concatenates two bf16 tensors `a[rows, a_cols]` and `b[rows, b_cols]`, packed for `qmmf` BF16.
    pub fn projHConcat(w: *Weights, a: core.checkpoint.Tensor, a_cols: Share, b: core.checkpoint.Tensor, b_cols: Share, rows: Share) !qmmf.Weight {
        if (a.dtype != .bf16 or b.dtype != .bf16) return error.UnexpectedTensor;
        const n = rows.len;
        const k = a_cols.len + b_cols.len;
        if (n == 0 or k == 0 or k % qmmf.group != 0) return error.SplitNotOnBlocks;
        if (rows.lo + n > a.dim(0) or rows.lo + n > b.dim(0)) return error.SplitOutOfRange;
        if (a_cols.lo + a_cols.len > a.dim(1) or b_cols.lo + b_cols.len > b.dim(1)) return error.SplitOutOfRange;
        const aw = a.dim(1);
        const bw = b.dim(1);
        const npad = fp8.padded(n);
        const raw = try w.gpa.alloc(u16, n * k);
        defer w.gpa.free(raw);
        for (0..n) |i| {
            const r = rows.lo + i;
            @memcpy(std.mem.sliceAsBytes(raw[i * k ..][0..a_cols.len]), a.bytes[(r * aw + a_cols.lo) * 2 ..][0 .. a_cols.len * 2]);
            @memcpy(std.mem.sliceAsBytes(raw[i * k + a_cols.len ..][0..b_cols.len]), b.bytes[(r * bw + b_cols.lo) * 2 ..][0 .. b_cols.len * 2]);
        }
        const packed_buf = try w.gpa.alloc(u16, npad * k);
        defer w.gpa.free(packed_buf);
        qmmf.packBf16(packed_buf, raw, n, k);
        const codes = try w.upload(std.mem.sliceAsBytes(packed_buf));
        return cuda.modelopt.bf16Weight(codes, n, k);
    }

    pub fn widen(w: *Weights, t: core.checkpoint.Tensor) !u64 {
        if (t.dtype != .bf16) return error.UnexpectedTensor;
        const v = try w.gpa.alloc(f32, t.numel());
        defer w.gpa.free(v);
        for (v, 0..) |*o, i| o.* = bf16At(t.bytes, i);
        return w.upload(std.mem.sliceAsBytes(v));
    }

    /// `parts` stacked by rows and inputs `cols`, packed, uploaded, and pinned to single K-slice (`sk = 1`).
    pub fn projPin1(w: *Weights, parts: []const Part, cols: Share) !qmmf.Weight {
        return qmmf.pinned(try w.proj(parts, cols), 1);
    }

    /// gate and up [width, hidden] by the rank's rows, down [hidden, width] by its inputs.
    fn ffn(w: *Weights, gate: names.Proj, up: names.Proj, down: names.Proj, at: Rank) !Ffn {
        const width = gate.rows();
        const s = try partition.ffn(width, at.rank, at.world);
        return .{
            .gate_up = try w.projPin1(&.{ .{ .p = gate, .rows = s }, .{ .p = up, .rows = s } }, .{ .lo = 0, .len = gate.cols() }),
            .down = try w.projPin1(&.{.{ .p = down, .rows = .{ .lo = 0, .len = down.rows() } }}, s),
            .width = s.len,
        };
    }

    /// Layer `l`'s MLP on rank `at`: replicated norms, router and latent projections; FFN and expert widths split.
    pub fn mlp(w: *Weights, l: names.Layer, c: Config, at: Rank) !Mlp {
        return w.mlpEx(l, c, at, false);
    }

    pub fn mlpEx(w: *Weights, l: names.Layer, c: Config, at: Rank, shard_replicated: bool) !Mlp {
        const all: Share = .{ .lo = 0, .len = c.hidden };
        switch (l.mlp) {
            .dense4, .moe4 => return @import("weights_nvfp4.zig").mlp(w, l, c, at),
            .dense => |m| return .{
                .norm = try w.upload(l.post_attn_norm.bytes),
                .post_norm = try w.widen(m.post_norm),
                .post_norm_bf16 = try w.upload(m.post_norm.bytes),
                .body = .{ .dense = try w.ffn(m.gate, m.up, m.down, at) },
            },
            .moe_bf16 => |m| {
                const share = try partition.expert(c, at.rank, at.world);
                const ss = try partition.ffn(m.shared.gate.rows(), at.rank, at.world);
                const do_shard_ld = shard_replicated and at.world >= 2 and (c.latent % (64 * at.world) == 0);
                const ld_part: Share = .{ .lo = at.rank * (c.latent / at.world), .len = c.latent / at.world };
                const ds_part: ?qmmf.Weight = if (do_shard_ld)
                    try w.projPin1(&.{
                        .{ .p = m.latent_down, .rows = ld_part },
                        .{ .p = m.shared.gate, .rows = ss },
                        .{ .p = m.shared.up, .rows = ss },
                    }, all)
                else
                    null;
                var h = try hostBf16Experts(w.gpa, m, share);
                defer h.deinit(w.gpa);
                return .{
                    .norm = try w.upload(l.post_attn_norm.bytes),
                    .post_norm = try w.widen(m.shared.post_norm),
                    .post_norm_bf16 = try w.upload(m.shared.post_norm.bytes),
                    .body = .{ .moe = .{
                        .router = try w.upload(m.router.bytes),
                        .router_q = try w.proj(&.{.{ .p = .{ .bf16 = m.router }, .rows = .{ .lo = 0, .len = c.experts } }}, all),
                        .bias = try w.upload(m.bias.bytes),
                        .down_shared = try w.projPin1(&.{
                            .{ .p = m.latent_down, .rows = .{ .lo = 0, .len = c.latent } },
                            .{ .p = m.shared.gate, .rows = ss },
                            .{ .p = m.shared.up, .rows = ss },
                        }, all),
                        .down_shared_part = ds_part,
                        .ld_shards = if (do_shard_ld) at.world else 1,
                        .latent_up = try w.projPin1(&.{.{ .p = m.latent_up, .rows = all }}, .{ .lo = 0, .len = c.latent }),
                        .experts = .{
                            .format = .bf16,
                            .swiglu = true,
                            .up = try w.upload(std.mem.sliceAsBytes(h.up)),
                            .down = try w.upload(std.mem.sliceAsBytes(h.down)),
                            .width = share.len,
                            .dims = c.latent,
                            .experts = c.experts,
                            .limit = c.swiglu_limit,
                        },
                        .shared_down = try w.projPin1(&.{.{ .p = m.shared.down, .rows = .{ .lo = 0, .len = m.shared.down.rows() } }}, ss),
                        .shared_width = ss.len,
                    } },
                };
            },
            .moe_exl3 => |m| {
                const ss = try partition.ffn(m.shared.gate.rows(), at.rank, at.world);
                const do_shard_ld = shard_replicated and at.world >= 2 and (c.latent % (64 * at.world) == 0);
                const ld_part: Share = .{ .lo = at.rank * (c.latent / at.world), .len = c.latent / at.world };
                const ds_part: ?qmmf.Weight = if (do_shard_ld)
                    try w.projPin1(&.{
                        .{ .p = m.latent_down, .rows = ld_part },
                        .{ .p = m.shared.gate, .rows = ss },
                        .{ .p = m.shared.up, .rows = ss },
                    }, all)
                else
                    null;
                const exl3_layer = try exl3_mod.loadLayer(w, m.ck, m.layer, m.experts, m.width, m.latent, c.swiglu_limit, at);
                return .{
                    .norm = try w.upload(l.post_attn_norm.bytes),
                    .post_norm = try w.widen(m.shared.post_norm),
                    .post_norm_bf16 = try w.upload(m.shared.post_norm.bytes),
                    .body = .{ .moe = .{
                        .router = try w.upload(m.router.bytes),
                        .router_q = try w.proj(&.{.{ .p = .{ .bf16 = m.router }, .rows = .{ .lo = 0, .len = c.experts } }}, all),
                        .bias = try w.upload(m.bias.bytes),
                        .down_shared = try w.projPin1(&.{
                            .{ .p = m.latent_down, .rows = .{ .lo = 0, .len = c.latent } },
                            .{ .p = m.shared.gate, .rows = ss },
                            .{ .p = m.shared.up, .rows = ss },
                        }, all),
                        .down_shared_part = ds_part,
                        .ld_shards = if (do_shard_ld) at.world else 1,
                        .latent_up = try w.projPin1(&.{.{ .p = m.latent_up, .rows = all }}, .{ .lo = 0, .len = c.latent }),
                        .experts = .{ .format = .bf16, .up = 0, .down = 0, .width = m.width, .dims = m.latent, .experts = m.experts, .limit = c.swiglu_limit },
                        .shared_down = try w.projPin1(&.{.{ .p = m.shared.down, .rows = .{ .lo = 0, .len = m.shared.down.rows() } }}, ss),
                        .shared_width = ss.len,
                        .exl3 = exl3_layer,
                    } },
                };
            },
            .moe_fitq2 => |m| {
                const ss = try partition.ffn(m.shared.gate.rows(), at.rank, at.world);
                const do_shard_ld = shard_replicated and at.world >= 2 and (c.latent % (64 * at.world) == 0);
                const ld_part: Share = .{ .lo = at.rank * (c.latent / at.world), .len = c.latent / at.world };
                const ds_part: ?qmmf.Weight = if (do_shard_ld)
                    try w.projPin1(&.{
                        .{ .p = m.latent_down, .rows = ld_part },
                        .{ .p = m.shared.gate, .rows = ss },
                        .{ .p = m.shared.up, .rows = ss },
                    }, all)
                else
                    null;
                const fq2_layer = try fitq2_mod.loadLayer(w, m.ck, m.layer, m.experts, m.width, m.latent, c.swiglu_limit, at);
                return .{
                    .norm = try w.upload(l.post_attn_norm.bytes),
                    .post_norm = try w.widen(m.shared.post_norm),
                    .post_norm_bf16 = try w.upload(m.shared.post_norm.bytes),
                    .body = .{ .moe = .{
                        .router = try w.upload(m.router.bytes),
                        .router_q = try w.proj(&.{.{ .p = .{ .bf16 = m.router }, .rows = .{ .lo = 0, .len = c.experts } }}, all),
                        .bias = try w.upload(m.bias.bytes),
                        .down_shared = try w.projPin1(&.{
                            .{ .p = m.latent_down, .rows = .{ .lo = 0, .len = c.latent } },
                            .{ .p = m.shared.gate, .rows = ss },
                            .{ .p = m.shared.up, .rows = ss },
                        }, all),
                        .down_shared_part = ds_part,
                        .ld_shards = if (do_shard_ld) at.world else 1,
                        .latent_up = try w.projPin1(&.{.{ .p = m.latent_up, .rows = all }}, .{ .lo = 0, .len = c.latent }),
                        .experts = .{ .format = .bf16, .up = 0, .down = 0, .width = m.width, .dims = m.latent, .experts = m.experts, .limit = c.swiglu_limit },
                        .shared_down = try w.projPin1(&.{.{ .p = m.shared.down, .rows = .{ .lo = 0, .len = m.shared.down.rows() } }}, ss),
                        .shared_width = ss.len,
                        .fitq2 = fq2_layer,
                    } },
                };
            },
            .moe => |m| {
                const share = try partition.expert(c, at.rank, at.world);
                const ss = try partition.ffn(m.shared.gate.rows(), at.rank, at.world);
                const do_shard_ld = shard_replicated and at.world >= 2 and (c.latent % (64 * at.world) == 0);
                const ld_part: Share = .{ .lo = at.rank * (c.latent / at.world), .len = c.latent / at.world };
                const ds_part: ?qmmf.Weight = if (do_shard_ld)
                    try w.projPin1(&.{
                        .{ .p = m.latent_down, .rows = ld_part },
                        .{ .p = m.shared.gate, .rows = ss },
                        .{ .p = m.shared.up, .rows = ss },
                    }, all)
                else
                    null;
                var h = try hostExperts(w.gpa, m, share);
                defer h.deinit(w.gpa);
                return .{
                    .norm = try w.upload(l.post_attn_norm.bytes),
                    .post_norm = try w.widen(m.shared.post_norm),
                    .post_norm_bf16 = try w.upload(m.shared.post_norm.bytes),
                    .body = .{ .moe = .{
                        .router = try w.upload(m.router.bytes),
                        .router_q = try w.proj(&.{.{ .p = .{ .bf16 = m.router }, .rows = .{ .lo = 0, .len = c.experts } }}, all),
                        .bias = try w.upload(m.bias.bytes),
                        .down_shared = try w.projPin1(&.{
                            .{ .p = m.latent_down, .rows = .{ .lo = 0, .len = c.latent } },
                            .{ .p = m.shared.gate, .rows = ss },
                            .{ .p = m.shared.up, .rows = ss },
                        }, all),
                        .down_shared_part = ds_part,
                        .ld_shards = if (do_shard_ld) at.world else 1,
                        .latent_up = try w.projPin1(&.{.{ .p = m.latent_up, .rows = all }}, .{ .lo = 0, .len = c.latent }),
                        .experts = .{
                            .format = .fp8g,
                            .up = try w.upload(std.mem.sliceAsBytes(h.up)),
                            .down = try w.upload(std.mem.sliceAsBytes(h.down)),
                            .up_scale = try w.upload(std.mem.sliceAsBytes(h.up_scale)),
                            .down_scale = try w.upload(std.mem.sliceAsBytes(h.down_scale)),
                            .width = share.len,
                            .dims = c.latent,
                            .experts = c.experts,
                            .limit = c.swiglu_limit,
                        },
                        .shared_down = try w.projPin1(&.{.{ .p = m.shared.down, .rows = .{ .lo = 0, .len = m.shared.down.rows() } }}, ss),
                        .shared_width = ss.len,
                    } },
                };
            },
        }
    }

    /// Layer `l`'s Engram block (at `layer` index) on rank `at`: checks lookup_table, slices heads and input columns.
    pub fn engram(w: *Weights, l: names.Layer, c: Config, layer_idx: usize, at: Rank) !Engram {
        const slot = c.engramSlot(layer_idx) orelse return error.NotEngramLayer;
        const g = l.engram orelse return error.NotEngramLayer;
        var why: config.Why = .{};
        try engram_hash.check(c, &why);
        try engram_hash.checkMap(g.map.bytes, &why);
        const part = try partition.Engram.of(c, at.rank, at.world);
        const map = try w.gpa.dupe(u8, g.map.bytes);
        errdefer w.gpa.free(map);
        try w.host_bufs.append(w.gpa, map);

        const all: Share = .{ .lo = 0, .len = c.hidden };
        const parts = [5]Part{
            .{ .p = g.value, .rows = all },
            .{ .p = g.keys[0], .rows = all },
            .{ .p = g.keys[1], .rows = all },
            .{ .p = g.keys[2], .rows = all },
            .{ .p = g.keys[3], .rows = all },
        };
        const norms_slice = g.head_norms[part.heads.lo..][0..part.heads.len];
        const repeats = config.engram_heads / part.heads.len;
        var norm_once: usize = 0;
        for (norms_slice) |t| norm_once += t.bytes.len;
        const tiled_norms = try w.gpa.alloc(u8, norm_once * repeats);
        defer w.gpa.free(tiled_norms);
        for (0..repeats) |rep| {
            var off = rep * norm_once;
            for (norms_slice) |t| {
                @memcpy(tiled_norms[off..][0..t.bytes.len], t.bytes);
                off += t.bytes.len;
            }
        }

        const biases = [5]core.checkpoint.Tensor{ g.value_bias, g.key_biases[0], g.key_biases[1], g.key_biases[2], g.key_biases[3] };
        return .{
            .slot = slot,
            .part = part,
            .map = map,
            .head_norms = try w.upload(tiled_norms),
            .proj = try w.proj(&parts, part.cols),
            .bias = if (part.bias) try w.stackTensors(&biases) else null,
            .norm_keys = try w.stackTensors(&g.norm_keys),
            .norm_queries = try w.stackTensors(&g.norm_queries),
            .pre_gamma = try w.upload(g.pre_gamma.bytes),
            .stream_scales = try w.stackTensors(&g.stream_scales),
        };
    }
};

test {
    _ = @import("weights_test.zig");
    _ = @import("weights_nvfp4.zig");
}
