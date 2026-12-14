//! Allocation sizes shared by Inkling load preflight and the real loader.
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
pub const SmallLayout = struct { total_bytes: usize, emb_norm_it: SmallItem, out_rq_it: SmallItem, out_norm_it: SmallItem, all_msg_it: SmallItem, ctrl_items: [C.LOOP_CORE_LAYERS][4]CtrlItems, l_items: [C.NUM_LAYERS]LayerItems };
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
pub const Kind = enum { host, device, automatic, cpu };
pub const Entry = struct { bytes: usize = 0, kind: Kind = .device };
pub const Scratch = struct {
    tokens_buf: Entry = .{},
    out_tok_buf: Entry = .{},
    p_buf: Entry = .{},
    partial_buf: Entry = .{},
    prelude_buf: Entry = .{},
    bank0_buf: Entry = .{},
    bank1_buf: Entry = .{},
    blocks_buf: Entry = .{},
    msg_weights_buf: Entry = .{},
    hm_norm_buf: Entry = .{},
    zeta_buf: Entry = .{},
    ar_buf: Entry = .{},
    norm_buf: Entry = .{},
    qgrs_buf: Entry = .{},
    kv_raw_buf: Entry = .{},
    k_conv_buf: Entry = .{},
    v_conv_buf: Entry = .{},
    k_dyn_proj_buf: Entry = .{},
    v_dyn_proj_buf: Entry = .{},
    q_f16_buf: Entry = .{},
    r_f16_buf: Entry = .{},
    attn_split_buf: Entry = .{},
    attn_out_buf: Entry = .{},
    attn_dense_buf: Entry = .{},
    router_logits_buf: Entry = .{},
    route_ids_buf: Entry = .{},
    route_weights_buf: Entry = .{},
    moe_act_buf: Entry = .{},
    bucket_tok_buf: Entry = .{},
    bucket_wt_buf: Entry = .{},
    bucket_chunk_cnt_buf: Entry = .{},
    bucket_chunk_off_buf: Entry = .{},
    inv_pos_buf: Entry = .{},
    tile_meta_buf: Entry = .{},
    total_tiles_buf: Entry = .{},
    gu_bucket_buf: Entry = .{},
    act_bucket_f16_buf: Entry = .{},
    x_f16_buf: Entry = .{},
    splitk_buf: Entry = .{},
    argmax_vals_buf: Entry = .{},
    argmax_idxs_buf: Entry = .{},
    logits_buf: Entry = .{},
    host_logits: Entry = .{},
    conv_hist_buf: Entry = .{},
    x_f16_stride: usize = 0,
    pub fn init(chunk_rows: u32, vocab: u32, unpadded: u32, buckets: bool, splitk: bool) Scratch {
        var m: Scratch = .{};
        const mr: usize = chunk_rows;
        const h: usize = C.HIDDEN_SIZE;
        const kv: usize = C.KV_DIM;
        const qd: usize = C.Q_DIM;

        m.tokens_buf = .{ .bytes = mr * 4, .kind = .host };
        m.out_tok_buf = .{ .bytes = 64, .kind = .host };
        m.p_buf = .{ .bytes = mr * h * 4, .kind = .device };
        m.partial_buf = .{ .bytes = mr * h * 4, .kind = .device };
        m.prelude_buf = .{ .bytes = mr * h * 4, .kind = .device };
        m.bank0_buf = .{ .bytes = mr * h * 4, .kind = .device };
        m.bank1_buf = .{ .bytes = mr * h * 4, .kind = .device };
        m.blocks_buf = .{ .bytes = mr * 4 * h * 4, .kind = .device };
        m.msg_weights_buf = .{ .bytes = kink2.LOOP_MSG_COUNT * mr * 2 * 4, .kind = .device };
        m.hm_norm_buf = .{ .bytes = 3 * mr * (2 * h) * 4, .kind = .device };
        m.zeta_buf = .{ .bytes = 3 * mr * C.GATE_RANK * 4, .kind = .device };
        m.ar_buf = .{ .bytes = 3 * mr * h * 4, .kind = .device };
        m.norm_buf = .{ .bytes = 3 * mr * h * 4, .kind = .device };
        m.qgrs_buf = .{ .bytes = mr * C.QGRS_STRIDE * 4, .kind = .device };
        m.kv_raw_buf = .{ .bytes = 2 * mr * kv * 4, .kind = .device };
        m.k_conv_buf = .{ .bytes = mr * kv * 4, .kind = .device };
        m.v_conv_buf = .{ .bytes = mr * kv * 4, .kind = .device };
        m.k_dyn_proj_buf = .{ .bytes = mr * C.DYN_CONV_DIM * 4, .kind = .device };
        m.v_dyn_proj_buf = .{ .bytes = mr * C.DYN_CONV_DIM * 4, .kind = .device };
        m.q_f16_buf = .{ .bytes = mr * qd * 2, .kind = .device };
        m.r_f16_buf = .{ .bytes = mr * C.REL_DIM * 2, .kind = .device };
        m.attn_split_buf = .{ .bytes = @as(usize, C.ATTN_SPLIT_MAX_ROWS) * @as(usize, C.NUM_HEADS) * @as(usize, C.ATTN_MAX_SPLITS) * @as(usize, kink2.ATTN_SPLIT_STRIDE) * 4, .kind = .device };
        m.attn_out_buf = .{ .bytes = mr * qd * 4, .kind = .device };
        m.attn_dense_buf = .{ .bytes = mr * h * 4, .kind = .device };
        m.router_logits_buf = .{ .bytes = mr * C.NUM_EXPERTS * 4, .kind = .device };
        m.route_ids_buf = .{ .bytes = mr * C.TOP_K * 4, .kind = .device };
        m.route_weights_buf = .{ .bytes = mr * C.TOP_K * 4, .kind = .device };
        m.moe_act_buf = .{ .bytes = mr * C.TOP_K * C.FFN_INTERMEDIATE * 4, .kind = .device };

        if (buckets) {
            const total_pairs: usize = mr * C.TOP_K;
            const max_tiles: usize = kink2.maxBucketTiles(chunk_rows, C.TOP_K);
            const par_bucket_bytes: usize = @as(usize, kprefill.MOE_BUCKET_PAR_CHUNKS) * @as(usize, C.NUM_EXPERTS) * 4;
            m.bucket_tok_buf = .{ .bytes = total_pairs * 4, .kind = .device };
            m.bucket_wt_buf = .{ .bytes = total_pairs * 4, .kind = .device };
            m.bucket_chunk_cnt_buf = .{ .bytes = par_bucket_bytes, .kind = .device };
            m.bucket_chunk_off_buf = .{ .bytes = par_bucket_bytes, .kind = .device };
            m.inv_pos_buf = .{ .bytes = total_pairs * 4, .kind = .device };
            m.tile_meta_buf = .{ .bytes = max_tiles * 3 * 4, .kind = .device };
            m.total_tiles_buf = .{ .bytes = C.TOTAL_TILES_BUF_BYTES, .kind = .device };
            m.gu_bucket_buf = .{ .bytes = total_pairs * (2 * @as(usize, C.FFN_INTERMEDIATE)) * 4, .kind = .device };
            m.act_bucket_f16_buf = .{ .bytes = total_pairs * C.FFN_INTERMEDIATE * 2, .kind = .device };
        }

        m.x_f16_stride = align256(mr * (2 * h) * 2);
        m.x_f16_buf = .{ .bytes = 3 * m.x_f16_stride, .kind = .device };
        if (splitk) {
            m.splitk_buf = .{ .bytes = C.SPLITK_BUF_BYTES, .kind = .device };
        }
        m.argmax_vals_buf = .{ .bytes = mr * @as(usize, kink2.ARGMAX_STAGE0_GROUPS) * 4, .kind = .device };
        m.argmax_idxs_buf = .{ .bytes = mr * @as(usize, kink2.ARGMAX_STAGE0_GROUPS) * 4, .kind = .device };
        m.logits_buf = .{ .bytes = @as(usize, vocab) * 4, .kind = .automatic };
        m.host_logits = .{ .bytes = @as(usize, unpadded) * 4, .kind = .cpu };

        m.conv_hist_buf = .{ .bytes = C.NUM_VISITS * C.CONV_VISIT_STRIDE, .kind = .device };
        return m;
    }
    pub fn deviceBytes(self: Scratch, uma: bool) u64 {
        var total: u64 = 0;
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| {
            if (comptime @FieldType(Scratch, name) == Entry) {
                const entry = @field(self, name);
                if (entry.bytes > 0 and (entry.kind == .device or (uma and entry.kind != .cpu))) total += @max(64, (entry.bytes + 15) & ~@as(usize, 15));
            }
        }
        return total;
    }
};

pub const LoadOptions = struct {
    context: u32,
    chunk_rows: u32,
    initial_global_ring: u32,
    buckets: bool,
    splitk: bool,
    paged: bool,
};

pub fn loadBytes(specs: anytype, vocab: u32, unpadded: u32, options: LoadOptions, uma: bool) u64 {
    var bytes: u64 = smallLayout().total_bytes;
    for (specs) |sp| bytes += (sp.byte_len + 4095) & ~@as(usize, 4095);
    bytes += Scratch.init(options.chunk_rows, vocab, unpadded, options.buckets, options.splitk).deviceBytes(uma);
    const local_ring = @min(options.context, C.SWA_WINDOW + options.chunk_rows);
    for (0..C.NUM_VISITS) |vi| {
        const global = C.visitSchedule(vi).is_global;
        if (global and options.paged) continue;
        const ring = if (global) options.initial_global_ring else local_ring;
        bytes += 2 * align256(@as(usize, C.NUM_KV_HEADS) * ring * C.HEAD_DIM * 2);
    }
    return bytes;
}
