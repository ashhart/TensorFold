//! Inkling 2's load sizes, one source for the loader and the VRAM pre-flight: the small tensors and the scratch.
const std = @import("std");
const C = @import("inkling2.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub const SmallItem = struct {
    off: usize,
    bytes: usize,
};

pub const CtrlItems = struct { down: SmallItem, forget: SmallItem, gain: SmallItem };

pub const LayerItems = struct {
    attn_rq: SmallItem = .{ .off = 0, .bytes = 0 },
    ffn_rq: SmallItem = .{ .off = 0, .bytes = 0 },
    qkv_norms: SmallItem = .{ .off = 0, .bytes = 0 },
    ffn_norm: SmallItem = .{ .off = 0, .bytes = 0 },
    k_conv: SmallItem = .{ .off = 0, .bytes = 0 },
    v_conv: SmallItem = .{ .off = 0, .bytes = 0 },
    attn_post_conv: SmallItem = .{ .off = 0, .bytes = 0 },
    ffn_post_conv: SmallItem = .{ .off = 0, .bytes = 0 },
    k_conv_proj: SmallItem = .{ .off = 0, .bytes = 0 },
    v_conv_proj: SmallItem = .{ .off = 0, .bytes = 0 },
    q_clip: SmallItem = .{ .off = 0, .bytes = 0 },
    rel_clip: SmallItem = .{ .off = 0, .bytes = 0 },
    rel_bias: SmallItem = .{ .off = 0, .bytes = 0 },
    router_w: SmallItem = .{ .off = 0, .bytes = 0 },
    router_b: SmallItem = .{ .off = 0, .bytes = 0 },
};

/// The small tensors' buffer: its size and where each tensor sits in it.
pub const SmallLayout = struct {
    total_bytes: usize,
    emb_norm_it: SmallItem,
    out_rq_it: SmallItem,
    out_norm_it: SmallItem,
    all_msg_it: SmallItem,
    ctrl_items: [C.LOOP_CORE_LAYERS][4]CtrlItems,
    l_items: [C.NUM_LAYERS]LayerItems,
};

/// The loader's small-tensor layout, every tensor at a 256-byte-aligned offset.
pub fn smallLayout() SmallLayout {
    var total_bytes: usize = 0;
    const reserve = struct {
        fn f(cur: *usize, n_bytes: usize) SmallItem {
            const off = cur.*;
            cur.* += align256(n_bytes);
            return .{ .off = off, .bytes = n_bytes };
        }
    }.f;

    const h_f32: usize = @as(usize, C.HIDDEN_SIZE) * 4;
    const emb_norm_it = reserve(&total_bytes, h_f32);
    const out_rq_it = reserve(&total_bytes, h_f32);
    const out_norm_it = reserve(&total_bytes, h_f32);
    const all_msg_it = reserve(&total_bytes, C.LOOP_CORE_LAYERS * 4 * h_f32);

    var ctrl_items: [C.LOOP_CORE_LAYERS][4]CtrlItems = undefined;
    for (0..C.LOOP_CORE_LAYERS) |ci| {
        for (0..4) |ri| {
            ctrl_items[ci][ri] = .{
                .down = reserve(&total_bytes, @as(usize, C.GATE_RANK) * (2 * @as(usize, C.HIDDEN_SIZE)) * 2),
                .forget = reserve(&total_bytes, @as(usize, C.HIDDEN_SIZE) * @as(usize, C.GATE_RANK) * 2),
                .gain = reserve(&total_bytes, @as(usize, C.HIDDEN_SIZE) * @as(usize, C.GATE_RANK) * 2),
            };
        }
    }

    var l_items: [C.NUM_LAYERS]LayerItems = undefined;
    for (0..C.NUM_LAYERS) |li| {
        const glob = C.isGlobalLayer(li);
        var it = LayerItems{};
        if (li >= 1) {
            it.attn_rq = reserve(&total_bytes, if (glob) 3 * h_f32 else h_f32);
        }
        it.ffn_rq = reserve(&total_bytes, h_f32);
        it.qkv_norms = reserve(&total_bytes, if (glob) 3 * h_f32 else h_f32);
        it.ffn_norm = reserve(&total_bytes, h_f32);
        it.k_conv = reserve(&total_bytes, @as(usize, C.KV_DIM) * C.CONV_TAPS * 4);
        it.v_conv = reserve(&total_bytes, @as(usize, C.KV_DIM) * C.CONV_TAPS * 4);
        it.attn_post_conv = reserve(&total_bytes, @as(usize, C.HIDDEN_SIZE) * C.CONV_TAPS * 4);
        it.ffn_post_conv = reserve(&total_bytes, @as(usize, C.HIDDEN_SIZE) * C.CONV_TAPS * 4);
        if (glob) {
            it.k_conv_proj = reserve(&total_bytes, @as(usize, C.DYN_CONV_DIM) * @as(usize, C.HIDDEN_SIZE) * 2);
            it.v_conv_proj = reserve(&total_bytes, @as(usize, C.DYN_CONV_DIM) * @as(usize, C.HIDDEN_SIZE) * 2);
        }
        it.q_clip = reserve(&total_bytes, @as(usize, C.Q_DIM) * 4);
        it.rel_clip = reserve(&total_bytes, @as(usize, C.REL_DIM) * 4);
        it.rel_bias = reserve(&total_bytes, @as(usize, C.REL_EXTENT) * @as(usize, C.D_REL) * 2);
        it.router_w = reserve(&total_bytes, @as(usize, C.NUM_EXPERTS) * @as(usize, C.HIDDEN_SIZE) * 2);
        it.router_b = reserve(&total_bytes, @as(usize, C.NUM_EXPERTS) * 4);
        l_items[li] = it;
    }
    return .{ .total_bytes = total_bytes, .emb_norm_it = emb_norm_it, .out_rq_it = out_rq_it, .out_norm_it = out_norm_it, .all_msg_it = all_msg_it, .ctrl_items = ctrl_items, .l_items = l_items };
}
/// How a scratch buffer is placed: device-local, host-visible (device-local on UMA), automatic, or plain CPU memory.
pub const Kind = enum { device, host, automatic, cpu };
pub const Entry = struct { bytes: usize = 0, kind: Kind = .device };

/// The prefill scratch initEx makes at `rows` a chunk, in its order; the bucket and split-k buffers when they are.
pub const Scratch = struct {
    entries: [48]Entry = @splat(.{}),
    n: usize = 0,

    fn add(s: *Scratch, bytes: usize, kind: Kind) void {
        s.entries[s.n] = .{ .bytes = bytes, .kind = kind };
        s.n += 1;
    }

    pub fn init(chunk_rows: u32, vocab: u32, unpadded: u32, buckets: bool, splitk: bool) Scratch {
        var s: Scratch = .{};
        const mr: usize = chunk_rows;
        const h: usize = C.HIDDEN_SIZE;
        const kv: usize = C.KV_DIM;
        const qd: usize = C.Q_DIM;
        s.add(mr * 4, .host); // tokens
        s.add(64, .host); // out_tok
        for (0..5) |_| s.add(mr * h * 4, .device); // p, partial, prelude, bank0, bank1
        s.add(mr * 4 * h * 4, .device); // blocks
        s.add(kink2.LOOP_MSG_COUNT * mr * 2 * 4, .device); // msg_weights
        s.add(3 * mr * (2 * h) * 4, .device); // hm_norm
        s.add(3 * mr * C.GATE_RANK * 4, .device); // zeta
        s.add(3 * mr * h * 4, .device); // ar
        s.add(3 * mr * h * 4, .device); // norm
        s.add(mr * C.QGRS_STRIDE * 4, .device); // qgrs
        s.add(2 * mr * kv * 4, .device); // kv_raw
        s.add(mr * kv * 4, .device); // k_conv
        s.add(mr * kv * 4, .device); // v_conv
        s.add(mr * C.DYN_CONV_DIM * 4, .device); // k_dyn_proj
        s.add(mr * C.DYN_CONV_DIM * 4, .device); // v_dyn_proj
        s.add(mr * qd * 2, .device); // q_f16
        s.add(mr * C.REL_DIM * 2, .device); // r_f16
        s.add(@as(usize, C.ATTN_SPLIT_MAX_ROWS) * C.NUM_HEADS * C.ATTN_MAX_SPLITS * kink2.ATTN_SPLIT_STRIDE * 4, .device);
        s.add(mr * qd * 4, .device); // attn_out
        s.add(mr * h * 4, .device); // attn_dense
        s.add(mr * C.NUM_EXPERTS * 4, .device); // router_logits
        s.add(mr * C.TOP_K * 4, .device); // route_ids
        s.add(mr * C.TOP_K * 4, .device); // route_weights
        s.add(mr * C.TOP_K * C.FFN_INTERMEDIATE * 4, .device); // moe_act
        if (buckets) {
            const pairs: usize = mr * C.TOP_K;
            const par: usize = @as(usize, kprefill.MOE_BUCKET_PAR_CHUNKS) * C.NUM_EXPERTS * 4;
            for ([_]usize{ pairs * 4, pairs * 4, par, par, pairs * 4, @as(usize, kink2.maxBucketTiles(chunk_rows, C.TOP_K)) * 3 * 4, C.TOTAL_TILES_BUF_BYTES }) |n| s.add(n, .device);
            s.add(pairs * (2 * @as(usize, C.FFN_INTERMEDIATE)) * 4, .device); // gu_bucket
            s.add(pairs * C.FFN_INTERMEDIATE * 2, .device); // act_bucket_f16
        }
        s.add(3 * align256(mr * (2 * h) * 2), .device); // x_f16: three 256-aligned strides
        if (splitk) s.add(C.SPLITK_BUF_BYTES, .device);
        s.add(mr * kink2.ARGMAX_STAGE0_GROUPS * 4, .device); // argmax_vals
        s.add(mr * kink2.ARGMAX_STAGE0_GROUPS * 4, .device); // argmax_idxs
        s.add(@as(usize, vocab) * 4, .automatic); // logits
        s.add(@as(usize, unpadded) * 4, .cpu); // host_logits
        s.add(C.NUM_VISITS * C.CONV_VISIT_STRIDE, .device); // conv_hist
        return s;
    }

    /// The device memory the buffers take as the allocator places them: at least 64 bytes, 16-byte aligned; on UMA
    /// the host-visible and automatic buffers too.
    pub fn deviceBytes(s: Scratch, uma: bool) u64 {
        var total: u64 = 0;
        for (s.entries[0..s.n]) |e| {
            if (e.kind == .cpu or (!uma and (e.kind == .host or e.kind == .automatic))) continue;
            total += @max(64, (e.bytes + 15) & ~@as(usize, 15));
        }
        return total;
    }

    /// The device-only buffers' raw sizes: what initEx always asks the device for (no buckets, no split-k).
    pub fn alwaysDeviceBytes(s: Scratch) u64 {
        var total: u64 = 0;
        for (s.entries[0..s.n]) |e| if (e.kind == .device) {
            total += e.bytes;
        };
        return total;
    }
};
