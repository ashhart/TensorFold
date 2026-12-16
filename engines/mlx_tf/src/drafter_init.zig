//! drafter: init in their own module.
const owner_mod = @import("drafter.zig");
const Drafter = owner_mod.Drafter;
const Model = owner_mod.Model;
const QkMatrix = owner_mod.QkMatrix;
const TopkEntry = owner_mod.TopkEntry;
const align64 = owner_mod.align64;
const block_size = owner_mod.block_size;
const copyBytes = owner_mod.copyBytes;
const dyn_width = owner_mod.dyn_width;
const getL = owner_mod.getL;
const head_dim = owner_mod.head_dim;
const head_width = owner_mod.head_width;
const hidden = owner_mod.hidden;
const intermediate = owner_mod.intermediate;
const kv_width = owner_mod.kv_width;
const mtl = owner_mod.mtl;
const num_layers = owner_mod.num_layers;
const packBf16ConcatToQk = owner_mod.packBf16ConcatToQk;
const packBf16Into = owner_mod.packBf16Into;
const q_width = owner_mod.q_width;
const rope_theta = owner_mod.rope_theta;
const selector_rank = owner_mod.selector_rank;
const shaders = owner_mod.shaders;
const span0_end = owner_mod.span0_end;
const span0_start = owner_mod.span0_start;
const span1_end = owner_mod.span1_end;
const span1_start = owner_mod.span1_start;
const st = owner_mod.st;
const std = owner_mod.std;
const tap_width = owner_mod.tap_width;
const w_mod = owner_mod.w_mod;
const window_size = owner_mod.window_size;
const allocBuf = owner_mod.Drafter.allocBuf;
const deinit = owner_mod.Drafter.deinit;
const max_ctx_batch = owner_mod.Drafter.max_ctx_batch;
const sums_stride = owner_mod.Drafter.sums_stride;

/// The drafter taps a `hidden`-wide target and copies its packed qk4 head rows up to `span1_end` by raw pointer.
pub fn checkTargetGeometry(hidden_size: usize, head_n: usize, head_k: usize) error{UnsupportedDFlashTarget}!void {
    if (hidden_size != hidden or head_k != hidden or head_n < span1_end) return error.UnsupportedDFlashTarget;
}

pub const Methods = struct {
    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, target: *Model, drafter_dir: []const u8) !Drafter {
        if (target.w.lm_head != .qk4) return error.UnsupportedDFlashLmHead;
        try checkTargetGeometry(target.c.hidden_size, target.w.lm_head.qk4.n, target.w.lm_head.qk4.k);
        var ckpt = try st.Checkpoint.openDir(a, drafter_dir);
        defer ckpt.close();

        const lib = try ctx.compileSource(shaders.dflash, .fast);
        errdefer lib.deinit();

        var d = Drafter{
            .a = a,
            .ctx = ctx,
            .target = target,
            .lib = lib,
            .p_row_sums = try ctx.makePipeline(lib, "dflash_row_sums"),
            .p_dyn_conv_sums = try ctx.makePipeline(lib, "dflash_dyn_conv_sums"),
            .p_dyn_conv_add_rms = try ctx.makePipeline(lib, "dflash_dyn_conv_add_rms_sums"),
            .p_qk_rope_store = try ctx.makePipeline(lib, "dflash_qk_rope_store"),
            .p_attn_sums = try ctx.makePipeline(lib, "dflash_attn_sums"),
            .p_sel_proj = try ctx.makePipeline(lib, "dflash_selector_proj"),
            .p_topk_span = try ctx.makePipeline(lib, "dflash_topk16_span"),
            .p_topk_merge = try ctx.makePipeline(lib, "dflash_topk16_merge"),
            .fc = undefined,
            .hidden_norm = undefined,
            .final_norm = undefined,
            .head_trimmed = undefined,
            .sel_hidden_proj = undefined,
            .layers = undefined,
            .pred_codebook = undefined,
            .succ_codebook = undefined,
            .ring_buf = undefined,
            .tokens_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
            .conv_out_buf = undefined,
            .dyn_buf = undefined,
            .ctx_h_buf = undefined,
            .ctx_normed_buf = undefined,
            .ctx_kv_buf = undefined,
            .sums_buf = undefined,
            .ctx_sums_buf = undefined,
            .proj_big_buf = undefined,
            .delta_buf = undefined,
            .act_buf = undefined,
            .q_block_buf = undefined,
            .k_block_buf = undefined,
            .v_block_buf = undefined,
            .inv_freq_buf = undefined,
            .logits_buf = undefined,
            .sel_proj_out_buf = undefined,
            .topk_partials_buf = undefined,
            .topk_out_buf = undefined,
        };
        errdefer d.deinit();

        // 1. Copy selector codebooks to host RAM (fast CPU tree search)
        const pred_t = try ckpt.get("candidate_selector.predecessor_codebook");
        const succ_t = try ckpt.get("candidate_selector.successor_codebook");
        d.pred_codebook = try a.alloc(u16, pred_t.elemCount());
        @memcpy(std.mem.sliceAsBytes(d.pred_codebook), pred_t.bytes);
        d.succ_codebook = try a.alloc(u16, succ_t.elemCount());
        @memcpy(std.mem.sliceAsBytes(d.succ_codebook), succ_t.bytes);

        // 2. Small weights buffer (norms, base_kernels, selector hidden_projection)
        {
            const hn = try ckpt.get("hidden_norm.weight");
            const fn_w = try ckpt.get("norm.weight");
            const hp = try ckpt.get("candidate_selector.hidden_projection.weight");
            var small_len: usize = align64(hn.bytes.len) + align64(fn_w.bytes.len) + align64(hp.bytes.len);
            small_len += num_layers * (2 * align64(hidden * 2) + 2 * align64(head_dim * 2) + 2 * align64(4 * hidden * 2));
            const sbuf = try d.allocBuf(small_len);
            var off: usize = 0;
            d.hidden_norm = copyBytes(sbuf, &off, hn.bytes);
            d.final_norm = copyBytes(sbuf, &off, fn_w.bytes);
            d.sel_hidden_proj = copyBytes(sbuf, &off, hp.bytes);

            var nb: [128]u8 = undefined;
            for (0..num_layers) |li| {
                d.layers[li].input_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "input_layernorm.weight")).bytes);
                d.layers[li].post_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "post_attention_layernorm.weight")).bytes);
                d.layers[li].q_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "self_attn.q_norm.weight")).bytes);
                d.layers[li].k_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "self_attn.k_norm.weight")).bytes);
                d.layers[li].attn_conv_base = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "attention_conv.base_kernel")).bytes);
                d.layers[li].mlp_conv_base = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "mlp_conv.base_kernel")).bytes);
            }
        }

        // 3. Quantize fc [5120, 25600] to 4-bit qk tiles
        {
            const fc_t = try ckpt.get("fc.weight");
            const fc_bytes = QkMatrix.byteSize(hidden, tap_width);
            const fc_buf = try d.allocBuf(fc_bytes);
            packBf16ConcatToQk(fc_buf.ptr, &.{.{ .src = fc_t.asSlice(u16), .n = hidden }}, hidden, tap_width);
            d.fc = .{ .ref = fc_buf.view(0), .n = hidden, .k = tap_width };
        }

        // 4. Quantize each DFlash2 layer's BF16 projections to 4-bit qk tiles
        var nb: [128]u8 = undefined;
        for (0..num_layers) |li| {
            const ac_bytes = QkMatrix.byteSize(dyn_width, hidden);
            const mc_bytes = QkMatrix.byteSize(dyn_width, hidden);
            const qkv_bytes = QkMatrix.byteSize(q_width + 2 * kv_width, hidden);
            const o_bytes = QkMatrix.byteSize(hidden, q_width);
            const gu_bytes = QkMatrix.byteSize(2 * intermediate, hidden);
            const dn_bytes = QkMatrix.byteSize(hidden, intermediate);
            const lbuf = try d.allocBuf(align64(ac_bytes) + align64(mc_bytes) + align64(qkv_bytes) + align64(o_bytes) + align64(gu_bytes) + align64(dn_bytes));
            var off: usize = 0;

            const ac_t = try getL(&ckpt, &nb, li, "attention_conv.kernel_projection.weight");
            d.layers[li].attn_conv_proj = packBf16Into(lbuf, &off, &.{.{ .src = ac_t.asSlice(u16), .n = dyn_width }}, dyn_width, hidden);

            const mc_t = try getL(&ckpt, &nb, li, "mlp_conv.kernel_projection.weight");
            d.layers[li].mlp_conv_proj = packBf16Into(lbuf, &off, &.{.{ .src = mc_t.asSlice(u16), .n = dyn_width }}, dyn_width, hidden);

            const q_t = try getL(&ckpt, &nb, li, "self_attn.q_proj.weight");
            const k_t = try getL(&ckpt, &nb, li, "self_attn.k_proj.weight");
            const v_t = try getL(&ckpt, &nb, li, "self_attn.v_proj.weight");
            const qkv_start = off;
            d.layers[li].qkv_proj = packBf16Into(lbuf, &off, &.{
                .{ .src = q_t.asSlice(u16), .n = q_width },
                .{ .src = k_t.asSlice(u16), .n = kv_width },
                .{ .src = v_t.asSlice(u16), .n = kv_width },
            }, q_width + 2 * kv_width, hidden);
            // kv_proj sits right after Q's tiles inside qkv_proj! Zero duplicate memory!
            const q_tile_bytes = (q_width / w_mod.qk_nt) * (hidden / w_mod.qk_gs) * w_mod.qk_block_bytes;
            d.layers[li].kv_proj = .{ .ref = lbuf.view(qkv_start + q_tile_bytes), .n = 2 * kv_width, .k = hidden };

            const o_t = try getL(&ckpt, &nb, li, "self_attn.o_proj.weight");
            d.layers[li].o_proj = packBf16Into(lbuf, &off, &.{.{ .src = o_t.asSlice(u16), .n = hidden }}, hidden, q_width);

            const g_t = try getL(&ckpt, &nb, li, "mlp.gate_proj.weight");
            const u_t = try getL(&ckpt, &nb, li, "mlp.up_proj.weight");
            d.layers[li].gate_up = packBf16Into(lbuf, &off, &.{
                .{ .src = g_t.asSlice(u16), .n = intermediate },
                .{ .src = u_t.asSlice(u16), .n = intermediate },
            }, 2 * intermediate, hidden);

            const dn_t = try getL(&ckpt, &nb, li, "mlp.down_proj.weight");
            d.layers[li].down_proj = packBf16Into(lbuf, &off, &.{.{ .src = dn_t.asSlice(u16), .n = hidden }}, hidden, intermediate);

            // Sliding-window KV caches [2048, 8, 128] bf16 (~4 MiB each)
            d.layers[li].k_ctx = try d.allocBuf(@as(usize, window_size) * kv_width * 2);
            d.layers[li].v_ctx = try d.allocBuf(@as(usize, window_size) * kv_width * 2);
        }

        // 5. Build trimmed LM head directly from target's already-packed qk lm_head (2 spans -> 98,592 tokens)
        {
            const g = hidden / w_mod.qk_gs;
            const tile_bytes = g * w_mod.qk_block_bytes;
            const t0_count = (span0_end - span0_start) / w_mod.qk_nt;
            const t1_count = (span1_end - span1_start) / w_mod.qk_nt;
            const t1_src_tile = span1_start / w_mod.qk_nt;
            const hbuf = try d.allocBuf(QkMatrix.byteSize(head_width, hidden));
            const src_ptr = target.w.lm_head.qk4.ref.ptr;
            @memcpy(hbuf.ptr[0 .. t0_count * tile_bytes], src_ptr[0 .. t0_count * tile_bytes]);
            @memcpy(hbuf.ptr[t0_count * tile_bytes ..][0 .. t1_count * tile_bytes], src_ptr[t1_src_tile * tile_bytes ..][0 .. t1_count * tile_bytes]);
            @memset(hbuf.ptr[(t0_count + t1_count) * tile_bytes ..][0..w_mod.qk_block_bytes], 0);
            d.head_trimmed = .{ .ref = hbuf.view(0), .n = head_width, .k = hidden };
        }

        // 6. Allocate tap ring & scratch buffers
        d.ring_buf = try d.allocBuf(@as(usize, window_size) * tap_width * 2);
        d.tokens_buf = try d.allocBuf(block_size * 4);
        d.h_buf = try d.allocBuf(@as(usize, block_size) * hidden * 2);
        d.normed_buf = try d.allocBuf(@as(usize, block_size) * hidden * 2);
        d.conv_out_buf = try d.allocBuf(@as(usize, block_size) * hidden * 2);
        d.dyn_buf = try d.allocBuf(@as(usize, block_size) * dyn_width * 2);
        d.ctx_h_buf = try d.allocBuf(@as(usize, max_ctx_batch) * hidden * 2);
        d.ctx_normed_buf = try d.allocBuf(@as(usize, max_ctx_batch) * hidden * 2);
        d.ctx_kv_buf = try d.allocBuf(@as(usize, max_ctx_batch) * 2 * kv_width * 2);
        d.sums_buf = try d.allocBuf(@as(usize, intermediate / 64) * sums_stride * 4);
        d.ctx_sums_buf = try d.allocBuf(@as(usize, tap_width / 64) * sums_stride * 4);
        d.proj_big_buf = try d.allocBuf(@as(usize, block_size) * (2 * intermediate) * 2);
        d.delta_buf = try d.allocBuf(@as(usize, block_size) * hidden * 2);
        d.act_buf = try d.allocBuf(@as(usize, block_size) * intermediate * 2);
        d.q_block_buf = try d.allocBuf(@as(usize, block_size) * q_width * 2);
        d.k_block_buf = try d.allocBuf(@as(usize, block_size) * kv_width * 2);
        d.v_block_buf = try d.allocBuf(@as(usize, block_size) * kv_width * 2);
        d.inv_freq_buf = try d.allocBuf(64 * 4);
        d.logits_buf = try d.allocBuf(@as(usize, block_size) * head_width * 2);
        d.sel_proj_out_buf = try d.allocBuf(15 * selector_rank * 4);
        d.topk_partials_buf = try d.allocBuf(15 * 16 * 16 * @sizeOf(TopkEntry));
        d.topk_out_buf = try d.allocBuf(15 * 16 * @sizeOf(TopkEntry));

        // Precompute exact f64 full 128-dim RoPE inverse frequencies (64 pairs)
        const inv_f = d.inv_freq_buf.slice(f32, 64);
        for (0..64) |i| {
            inv_f[i] = @floatCast(1.0 / std.math.pow(f64, rope_theta, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(head_dim))));
        }

        ctx.commitResidency();
        return d;
    }
};

test "DFlash drafter refuses a target whose width or packed head the trimmed head copy would overrun" {
    try checkTargetGeometry(5120, 248320, 5120);
    try checkTargetGeometry(5120, span1_end, 5120);
    const bad = [_][3]usize{
        .{ 4096, 248320, 4096 },         .{ 4096, 248320, 5120 }, .{ 5120, 248320, 4096 },
        .{ 5120, span1_end - 32, 5120 }, .{ 5120, 151936, 5120 }, .{ 0, 0, 0 },
    };
    for (bad) |g| try std.testing.expectError(error.UnsupportedDFlashTarget, checkTargetGeometry(g[0], g[1], g[2]));
}
