//! GLM-5.4 DFlash2 Metal pipeline loader and fail-closed bounds-checked dispatch helpers.
const std = @import("std");
const mtl = @import("metal");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");

const Ref = wt.Ref;

pub const TapArgs = extern struct {
    rows: u32,
    hidden: u32,
    ntaps: u32,
    tap_idx: u32,
};

pub const NormArgs = extern struct {
    rows: u32,
    width: u32,
    x_stride: u32,
    y_stride: u32,
    eps: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const ConvArgs = extern struct {
    rows: u32,
    width: u32,
    block: u32,
    groups: u32,
    side: u32,
    taps: u32,
    add_res: u32,
    pad0: u32 = 0,
};

pub const QkRopeArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pos0: u32,
    ring: u32,
    mode: u32,
    eps: f32,
};

pub const AttnArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pos0: u32,
    hi: u32,
    window: u32,
    ring: u32,
    floor: u32,
    blocks: u32,
    chunk: u32,
    first: u32,
    scale: f32,
    pad0: u32 = 0,
};

pub const LinearArgs = extern struct {
    rows: u32,
    K: u32,
    N: u32,
    x_stride: u32,
    y_stride: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const TopkArgs = extern struct {
    rows: u32,
    vocab: u32,
    k: u32,
    stride: u32,
    chunks: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const WalkArgs = extern struct {
    slots: u32,
    rank: u32,
    top: u32,
    vocab: u32,
    anchor_tok: u32,
    inv_t: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

fn ceilDiv(a: u32, b: u32) usize {
    return @intCast((@as(u64, a) + b - 1) / b);
}

fn mulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.BufferBoundsOverflow;
}

fn checkBuf(buf: mtl.Buffer, off: usize, need: usize) !void {
    const end = std.math.add(usize, off, need) catch return error.BufferBoundsOverflow;
    if (end > buf.length()) return error.BufferOutOfBounds;
}

pub const Pipelines = struct {
    tap: mtl.Pipeline,
    rms: mtl.Pipeline,
    conv: mtl.Pipeline,
    qk_rope_kv: mtl.Pipeline,
    attn: mtl.Pipeline,
    attn_merge: mtl.Pipeline,
    lin_bf16: mtl.Pipeline,
    lin_bf16_f32: mtl.Pipeline,
    topk_part: mtl.Pipeline,
    topk_join: mtl.Pipeline,
    walk: mtl.Pipeline,
    use_nax: bool = false,
    nax_lin_bf16: ?mtl.Pipeline = null,
    nax_lin_bf16_f32: ?mtl.Pipeline = null,

    const required = .{
        .{ "tap", "gl_df2_tap" },
        .{ "rms", "gl_df2_rms_norm" },
        .{ "conv", "gl_df2_conv" },
        .{ "qk_rope_kv", "gl_df2_qk_rope_kv" },
        .{ "attn", "gl_df2_attn" },
        .{ "attn_merge", "gl_df2_attn_merge" },
        .{ "lin_bf16", "gl_df2_linear_bf16" },
        .{ "lin_bf16_f32", "gl_df2_linear_bf16_f32" },
        .{ "topk_part", "gl_df2_topk_part" },
        .{ "topk_join", "gl_df2_topk_join" },
        .{ "walk", "gl_df2_walk" },
    };

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p: Pipelines = undefined;
        var made: usize = 0;
        errdefer inline for (required, 0..) |item, i| {
            if (i < made) @field(p, item[0]).deinit();
        };
        inline for (required, 0..) |item, i| {
            @field(p, item[0]) = try mtl.Pipeline.init(device, lib, item[1], false);
            made = i + 1;
        }
        p.use_nax = device.tensorUnits();
        p.nax_lin_bf16 = null;
        p.nax_lin_bf16_f32 = null;
        if (p.use_nax) {
            p.nax_lin_bf16 = mtl.Pipeline.init(device, lib, "gl_df2_nax_linear_bf16", false) catch null;
            p.nax_lin_bf16_f32 = mtl.Pipeline.init(device, lib, "gl_df2_nax_linear_bf16_f32", false) catch null;
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.nax_lin_bf16) |pl| pl.deinit();
        if (p.nax_lin_bf16_f32) |pl| pl.deinit();
        inline for (required) |item| @field(p.*, item[0]).deinit();
    }

    pub fn encodeRms(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: Ref,
        y: Ref,
        rows: u32,
        width: u32,
        eps: f32,
    ) !void {
        if (rows == 0 or width == 0 or !std.math.isFinite(eps) or eps <= 0) return error.InvalidDispatchDims;
        const xy_bytes = try mulUsize(try mulUsize(rows, width), 2);
        try checkBuf(x.buf, x.off, xy_bytes);
        try checkBuf(w.buf, w.off, try mulUsize(width, 2));
        try checkBuf(y.buf, y.off, xy_bytes);
        e.setPipeline(p.rms);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(NormArgs{ .rows = rows, .width = width, .x_stride = width, .y_stride = width, .eps = eps }, 3);
        e.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeConv(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        dyn: Ref,
        base: Ref,
        out: Ref,
        a: ConvArgs,
    ) !void {
        if (a.rows == 0 or a.width == 0 or a.block == 0 or a.groups == 0 or a.taps == 0 or a.taps > 4)
            return error.InvalidDispatchDims;
        if (a.side > 1 or (a.width % a.groups) != 0) return error.InvalidDispatchDims;
        const x_bytes = try mulUsize(try mulUsize(a.rows, a.width), 2);
        const dyn_w = try mulUsize(try mulUsize(2, a.taps), a.groups);
        const dyn_bytes = try mulUsize(try mulUsize(a.rows, dyn_w), 2);
        const base_bytes = try mulUsize(try mulUsize(try mulUsize(2, a.taps), a.width), 2);
        try checkBuf(x.buf, x.off, x_bytes);
        try checkBuf(dyn.buf, dyn.off, dyn_bytes);
        try checkBuf(base.buf, base.off, base_bytes);
        try checkBuf(out.buf, out.off, x_bytes);
        e.setPipeline(p.conv);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(dyn.buf, dyn.off, 1);
        e.setBuffer(base.buf, base.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setValue(a, 4);
        e.dispatchGroups(.{ .width = ceilDiv(a.width, 256), .height = a.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeQkRopeKv(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        q: Ref,
        k_in: Ref,
        v_in: Ref,
        qw: Ref,
        kw: Ref,
        inv_freq: mtl.Buffer,
        k_ring: mtl.Buffer,
        v_ring: mtl.Buffer,
        a: QkRopeArgs,
    ) !void {
        if (a.rows == 0 or a.kv_heads == 0 or a.ring == 0 or a.mode > 1) return error.InvalidDispatchDims;
        if (a.head_dim != 64 and a.head_dim != 128) return error.InvalidDispatchDims;
        if (a.mode == 1 and a.heads == 0) return error.InvalidDispatchDims;
        if (!std.math.isFinite(a.eps) or a.eps <= 0) return error.InvalidDispatchDims;
        const kv_row = try mulUsize(a.kv_heads, a.head_dim);
        const kv_bytes = try mulUsize(try mulUsize(a.rows, kv_row), 2);
        const ring_bytes = try mulUsize(try mulUsize(a.ring, kv_row), 2);
        const hd_bytes = try mulUsize(a.head_dim, 2);
        if (a.mode == 1) {
            const q_bytes = try mulUsize(try mulUsize(a.rows, try mulUsize(a.heads, a.head_dim)), 2);
            try checkBuf(q.buf, q.off, q_bytes);
            try checkBuf(qw.buf, qw.off, hd_bytes);
        }
        try checkBuf(k_in.buf, k_in.off, kv_bytes);
        try checkBuf(v_in.buf, v_in.off, kv_bytes);
        try checkBuf(kw.buf, kw.off, hd_bytes);
        try checkBuf(inv_freq, 0, @as(usize, a.head_dim / 2) * 4);
        try checkBuf(k_ring, 0, ring_bytes);
        try checkBuf(v_ring, 0, ring_bytes);
        const units: u32 = if (a.mode == 0) a.kv_heads else a.heads + a.kv_heads;
        e.setPipeline(p.qk_rope_kv);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_in.buf, k_in.off, 1);
        e.setBuffer(v_in.buf, v_in.off, 2);
        e.setBuffer(qw.buf, qw.off, 3);
        e.setBuffer(kw.buf, kw.off, 4);
        e.setBuffer(inv_freq, 0, 5);
        e.setBuffer(k_ring, 0, 6);
        e.setBuffer(v_ring, 0, 7);
        e.setValue(a, 8);
        e.dispatchGroups(.{ .width = units, .height = a.rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    }

    pub fn encodeAttn(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        q: Ref,
        k_ring: mtl.Buffer,
        v_ring: mtl.Buffer,
        pm: mtl.Buffer,
        pl: mtl.Buffer,
        po: mtl.Buffer,
        out: Ref,
        a: AttnArgs,
    ) !void {
        if (a.rows == 0 or a.heads == 0 or a.kv_heads == 0 or (a.heads % a.kv_heads) != 0)
            return error.InvalidDispatchDims;
        if ((a.head_dim != 64 and a.head_dim != 128) or a.ring == 0 or a.blocks == 0 or a.chunk == 0 or a.window == 0)
            return error.InvalidDispatchDims;
        if (!std.math.isFinite(a.scale) or a.scale <= 0) return error.InvalidDispatchDims;
        const q_bytes = try mulUsize(try mulUsize(a.rows, try mulUsize(a.heads, a.head_dim)), 2);
        const ring_bytes = try mulUsize(try mulUsize(a.ring, try mulUsize(a.kv_heads, a.head_dim)), 2);
        try checkBuf(q.buf, q.off, q_bytes);
        try checkBuf(k_ring, 0, ring_bytes);
        try checkBuf(v_ring, 0, ring_bytes);
        try checkBuf(out.buf, out.off, q_bytes);
        if (a.blocks > 1) {
            const parts = try mulUsize(try mulUsize(a.heads, a.rows), a.blocks);
            try checkBuf(pm, 0, try mulUsize(parts, 4));
            try checkBuf(pl, 0, try mulUsize(parts, 4));
            try checkBuf(po, 0, try mulUsize(try mulUsize(parts, a.head_dim), 4));
        }
        const g = a.heads / a.kv_heads;
        const gt = (g + 3) / 4;
        e.setPipeline(p.attn);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_ring, 0, 1);
        e.setBuffer(v_ring, 0, 2);
        e.setValue(a, 3);
        e.setBuffer(pm, 0, 4);
        e.setBuffer(pl, 0, 5);
        e.setBuffer(po, 0, 6);
        e.setBuffer(out.buf, out.off, 7);
        e.dispatchGroups(.{ .width = a.kv_heads * gt, .height = a.rows, .depth = a.blocks }, .{ .width = 32, .height = @min(g, 4), .depth = 1 });
        if (a.blocks > 1) {
            e.barrier();
            e.setPipeline(p.attn_merge);
            e.setBuffer(pm, 0, 0);
            e.setBuffer(pl, 0, 1);
            e.setBuffer(po, 0, 2);
            e.setValue(a, 3);
            e.setBuffer(out.buf, out.off, 4);
            e.dispatchGroups(.{ .width = a.heads, .height = a.rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }
    }

    pub fn encodeLinear(
        p: *const Pipelines,
        k: *const kn.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: Ref,
        y: Ref,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        allow_nax: bool,
    ) !void {
        if (rows == 0 or in_dim == 0 or out_dim == 0) return error.InvalidDispatchDims;
        try checkBuf(x.buf, x.off, try mulUsize(try mulUsize(rows, in_dim), 2));
        try checkBuf(w.buf, w.off, try mulUsize(try mulUsize(out_dim, in_dim), 2));
        try checkBuf(y.buf, y.off, try mulUsize(try mulUsize(rows, out_dim), 2));

        if (rows > 16 and k.use_nax and allow_nax and (in_dim % 32) == 0 and k.nax_lin_bf != null) {
            e.setPipeline(k.nax_lin_bf.?);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.buf, w.off, 1);
            e.setBuffer(y.buf, y.off, 2);
            e.setValue(kn.LinearArgs{ .rows = rows, .K = in_dim, .N = out_dim, .x_stride = in_dim, .y_stride = out_dim, .scale_cols = 0 }, 3);
            e.dispatchGroups(.{ .width = ceilDiv(out_dim, 64), .height = ceilDiv(rows, 64), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        const a = LinearArgs{ .rows = rows, .K = in_dim, .N = out_dim, .x_stride = in_dim, .y_stride = out_dim };
        if (p.use_nax and allow_nax and (in_dim % 32) == 0 and p.nax_lin_bf16 != null) {
            e.setPipeline(p.nax_lin_bf16.?);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.buf, w.off, 1);
            e.setBuffer(y.buf, y.off, 2);
            e.setValue(a, 3);
            e.dispatchGroups(.{ .width = ceilDiv(out_dim, 32), .height = ceilDiv(rows, 8), .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            return;
        }
        e.setPipeline(p.lin_bf16);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(.{ .width = ceilDiv(out_dim, 4), .height = ceilDiv(rows, 8), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }

    pub fn encodeLinearF32(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: Ref,
        y: Ref,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        allow_nax: bool,
    ) !void {
        if (rows == 0 or in_dim == 0 or out_dim == 0) return error.InvalidDispatchDims;
        try checkBuf(x.buf, x.off, try mulUsize(try mulUsize(rows, in_dim), 2));
        try checkBuf(w.buf, w.off, try mulUsize(try mulUsize(out_dim, in_dim), 2));
        try checkBuf(y.buf, y.off, try mulUsize(try mulUsize(rows, out_dim), 4));
        const a = LinearArgs{ .rows = rows, .K = in_dim, .N = out_dim, .x_stride = in_dim, .y_stride = out_dim };
        if (p.use_nax and allow_nax and (in_dim % 32) == 0 and p.nax_lin_bf16_f32 != null) {
            e.setPipeline(p.nax_lin_bf16_f32.?);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.buf, w.off, 1);
            e.setBuffer(y.buf, y.off, 2);
            e.setValue(a, 3);
            e.dispatchGroups(.{ .width = ceilDiv(out_dim, 32), .height = ceilDiv(rows, 8), .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            return;
        }
        e.setPipeline(p.lin_bf16_f32);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(.{ .width = ceilDiv(out_dim, 4), .height = ceilDiv(rows, 8), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }

    pub fn encodeTopk(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        logits: mtl.Buffer,
        pvals: mtl.Buffer,
        pids: mtl.Buffer,
        vals: mtl.Buffer,
        ids: mtl.Buffer,
        a: TopkArgs,
    ) !void {
        if (a.rows == 0 or a.vocab == 0 or a.k == 0 or a.k > 32 or a.stride < a.vocab or a.chunks == 0)
            return error.InvalidDispatchDims;
        if (@as(u64, a.chunks) * a.k > 256 * 16) return error.InvalidDispatchDims;
        try checkBuf(logits, 0, try mulUsize(try mulUsize(a.rows, a.stride), 4));
        const p_elems = try mulUsize(try mulUsize(a.rows, a.chunks), a.k);
        try checkBuf(pvals, 0, try mulUsize(p_elems, 4));
        try checkBuf(pids, 0, try mulUsize(p_elems, 4));
        const out_elems = try mulUsize(a.rows, a.k);
        try checkBuf(vals, 0, try mulUsize(out_elems, 4));
        try checkBuf(ids, 0, try mulUsize(out_elems, 4));

        e.setPipeline(p.topk_part);
        e.setBuffer(logits, 0, 0);
        e.setValue(a, 1);
        e.setBuffer(pvals, 0, 2);
        e.setBuffer(pids, 0, 3);
        e.dispatchGroups(.{ .width = a.chunks, .height = a.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();

        e.setPipeline(p.topk_join);
        e.setBuffer(pvals, 0, 0);
        e.setBuffer(pids, 0, 1);
        e.setValue(a, 2);
        e.setBuffer(vals, 0, 3);
        e.setBuffer(ids, 0, 4);
        e.dispatchGroups(.{ .width = a.rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeWalk(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        uv: mtl.Buffer,
        ui: mtl.Buffer,
        hid: mtl.Buffer,
        pred_cb: Ref,
        succ_cb: Ref,
        seq: mtl.Buffer,
        probs: mtl.Buffer,
        a: WalkArgs,
    ) !void {
        if (a.slots == 0 or a.rank == 0 or a.rank > 256 or a.top == 0 or a.top > 32 or a.vocab == 0)
            return error.InvalidDispatchDims;
        if (!std.math.isFinite(a.inv_t) or a.inv_t <= 0) return error.InvalidDispatchDims;
        try checkBuf(uv, 0, try mulUsize(try mulUsize(a.slots, a.top), 4));
        try checkBuf(ui, 0, try mulUsize(try mulUsize(a.slots, a.top), 4));
        try checkBuf(hid, 0, try mulUsize(try mulUsize(a.slots, a.rank), 2));
        const cb_bytes = try mulUsize(try mulUsize(a.vocab, a.rank), 2);
        try checkBuf(pred_cb.buf, pred_cb.off, cb_bytes);
        try checkBuf(succ_cb.buf, succ_cb.off, cb_bytes);
        try checkBuf(seq, 0, try mulUsize(a.slots + 1, 4));
        try checkBuf(probs, 0, try mulUsize(a.slots, 4));

        e.setPipeline(p.walk);
        e.setBuffer(uv, 0, 0);
        e.setBuffer(ui, 0, 1);
        e.setBuffer(hid, 0, 2);
        e.setBuffer(pred_cb.buf, pred_cb.off, 3);
        e.setBuffer(succ_cb.buf, succ_cb.off, 4);
        e.setValue(a, 5);
        e.setBuffer(seq, 0, 6);
        e.setBuffer(probs, 0, 7);
        e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
};

test "glm_loop dflash2_kernels: ABI struct sizes match Metal shader layouts" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(TapArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(NormArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(ConvArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(QkRopeArgs));
    try t.expectEqual(@as(usize, 56), @sizeOf(AttnArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(LinearArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(TopkArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(WalkArgs));
}
