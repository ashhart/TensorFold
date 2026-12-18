//! Weight loader & Metal buffer setup for Amazon-FMR/Ergo-dspark.
const owner_mod = @import("ergo_dspark.zig");
const std = owner_mod.std;
const shaders = owner_mod.shaders;
const mtl = owner_mod.mtl;
const st = owner_mod.st;
const w_mod = owner_mod.w_mod;
const Model = owner_mod.Model;
const QkMatrix = owner_mod.QkMatrix;
const Bf16Matrix = owner_mod.Bf16Matrix;
const Buffer = owner_mod.Buffer;
const BufferRef = owner_mod.BufferRef;
const DsLinear = owner_mod.DsLinear;
const DsparkLayer = owner_mod.DsparkLayer;
const ErgoDspark = owner_mod.ErgoDspark;
const ErgoDsparkConfig = owner_mod.ErgoDsparkConfig;
const ErgoDsparkOptions = owner_mod.ErgoDsparkOptions;
const align64 = owner_mod.align64;
const draft_mod = @import("drafter.zig");

fn getLayerTensor(ckpt: *const st.Checkpoint, buf: []u8, li: usize, suffix: []const u8) !st.Tensor {
    const name = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
    return ckpt.get(name);
}

fn copyBf16Checked(buf: Buffer, off: *usize, t: st.Tensor, expected_elems: usize) !BufferRef {
    if (t.dtype != .bf16 or t.bytes.len < expected_elems * 2) return error.InvalidShape;
    const start = off.*;
    @memcpy(buf.ptr[start .. start + expected_elems * 2], t.bytes[0 .. expected_elems * 2]);
    off.* = start + align64(expected_elems * 2);
    return buf.view(start);
}

fn packOrCopyLinear(
    d: *ErgoDspark,
    parts: []const draft_mod.Bf16Src,
    n_total: usize,
    k: usize,
    bf16_mode: bool,
) !DsLinear {
    if (bf16_mode) {
        const b = try d.allocBuf(align64(n_total * k * 2));
        var row_off: usize = 0;
        for (parts) |pt| {
            const bytes = std.mem.sliceAsBytes(pt.src[0 .. pt.n * k]);
            @memcpy(b.ptr[row_off .. row_off + bytes.len], bytes);
            row_off += bytes.len;
        }
        return .{ .bf16 = .{ .ref = b.view(0), .n = @intCast(n_total), .k = @intCast(k) } };
    }
    const qk_bytes = QkMatrix.byteSize(n_total, k);
    const b = try d.allocBuf(align64(qk_bytes));
    draft_mod.packBf16ConcatToQk(b.ptr, parts, n_total, k);
    return .{ .qk4 = .{ .ref = b.view(0), .n = @intCast(n_total), .k = @intCast(k) } };
}

fn check2dBf16(t: st.Tensor, n: usize, k: usize) ![]align(1) const u16 {
    if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != n or t.shape[1] != k or t.bytes.len < n * k * 2) {
        return error.InvalidShape;
    }
    return t.asSlice(u16);
}

pub const Methods = struct {
    pub fn init(
        a: std.mem.Allocator,
        ctx: *mtl.Context,
        target: *Model,
        drafter_dir: []const u8,
        opts: ErgoDsparkOptions,
    ) !ErgoDspark {
        const cfg = try ErgoDsparkConfig.load(a, drafter_dir);
        try cfg.validateForTarget(target.c);
        if (target.taps_buf == null) return error.TargetTapsDisabled;
        const H: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const Q: usize = @as(usize, cfg.num_heads) * cfg.head_dim;
        const KV: usize = @as(usize, cfg.num_kv_heads) * cfg.head_dim;
        const tap_w: usize = @as(usize, cfg.num_target_taps) * H;
        // Widths are u32 fields and propose adds q + 2 * kv in u32: refuse past that range instead of trapping.
        if (std.math.cast(u32, Q + 2 * KV) == null) return error.InvalidHeadGeometry;
        if (std.math.cast(u32, tap_w) == null) return error.InvalidTapGeometry;

        var ckpt = try st.Checkpoint.openDir(a, drafter_dir);
        defer ckpt.close();

        var owned_by_d = false;
        const lib = try ctx.compileSource(shaders.ergo_dspark, .fast);
        errdefer if (!owned_by_d) lib.deinit();

        const raw_win: u32 = opts.max_window orelse cfg.sliding_window;
        const ring_sz: u32 = @max(cfg.block_size * 2, @min(raw_win, target.max_context));

        const layers = try a.alloc(DsparkLayer, cfg.num_layers);
        errdefer if (!owned_by_d) a.free(layers);

        const p_row_sums = try ctx.makePipeline(lib, "ergo_dspark_row_sums");
        errdefer if (!owned_by_d) p_row_sums.deinit();
        const p_rmsnorm_sums = try ctx.makePipeline(lib, "ergo_dspark_rmsnorm_sums");
        errdefer if (!owned_by_d) p_rmsnorm_sums.deinit();
        const p_qk_rope_store = try ctx.makePipeline(lib, "ergo_dspark_qk_rope_store");
        errdefer if (!owned_by_d) p_qk_rope_store.deinit();
        const p_sw_attn = try ctx.makePipeline(lib, "ergo_dspark_sw_attn");
        errdefer if (!owned_by_d) p_sw_attn.deinit();
        const p_swiglu_sums = try ctx.makePipeline(lib, "ergo_dspark_swiglu_sums");
        errdefer if (!owned_by_d) p_swiglu_sums.deinit();
        const p_add_bf16 = try ctx.makePipeline(lib, "ergo_dspark_add_bf16");
        errdefer if (!owned_by_d) p_add_bf16.deinit();
        const p_markov_stage1 = try ctx.makePipeline(lib, "ergo_dspark_markov_argmax_stage1");
        errdefer if (!owned_by_d) p_markov_stage1.deinit();
        const p_markov_stage2 = try ctx.makePipeline(lib, "ergo_dspark_markov_argmax_stage2");
        errdefer if (!owned_by_d) p_markov_stage2.deinit();
        const p_confidence = try ctx.makePipeline(lib, "ergo_dspark_confidence");
        errdefer if (!owned_by_d) p_confidence.deinit();

        var d = ErgoDspark{
            .a = a,
            .ctx = ctx,
            .target = target,
            .c = cfg,
            .opts = opts,
            .ring_size = ring_sz,
            .tap_width = @intCast(tap_w),
            .q_width = @intCast(Q),
            .kv_width = @intCast(KV),
            .lib = lib,
            .p_row_sums = p_row_sums,
            .p_rmsnorm_sums = p_rmsnorm_sums,
            .p_qk_rope_store = p_qk_rope_store,
            .p_sw_attn = p_sw_attn,
            .p_swiglu_sums = p_swiglu_sums,
            .p_add_bf16 = p_add_bf16,
            .p_markov_stage1 = p_markov_stage1,
            .p_markov_stage2 = p_markov_stage2,
            .p_confidence = p_confidence,
            .fc = undefined,
            .hidden_norm = undefined,
            .final_norm = undefined,
            .layers = layers,
            .ring_buf = undefined,
            .tokens_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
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
            .argmax_val_buf = undefined,
            .argmax_idx_buf = undefined,
            .out_tok_buf = undefined,
            .out_val_buf = undefined,
            .conf_out_buf = undefined,
        };
        owned_by_d = true;
        errdefer d.deinit();
        // 1. Small norm weights buffer
        {
            const hn = try ckpt.get("hidden_norm.weight");
            const fn_w = try ckpt.get("norm.weight");
            const small_len = align64(H * 2) * 2 +
                @as(usize, cfg.num_layers) * (align64(H * 2) * 2 + align64(@as(usize, cfg.head_dim) * 2) * 2);
            const sbuf = try d.allocBuf(small_len);
            var off: usize = 0;
            d.hidden_norm = try copyBf16Checked(sbuf, &off, hn, H);
            d.final_norm = try copyBf16Checked(sbuf, &off, fn_w, H);

            var nb: [128]u8 = undefined;
            for (0..cfg.num_layers) |li| {
                d.layers[li].input_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "input_layernorm.weight"), H);
                d.layers[li].post_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "post_attention_layernorm.weight"), H);
                d.layers[li].q_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "self_attn.q_norm.weight"), cfg.head_dim);
                d.layers[li].k_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "self_attn.k_norm.weight"), cfg.head_dim);
            }
        }

        // 2. Tap projector fc [H, num_target_taps * H]
        {
            const fc_t = try ckpt.get("fc.weight");
            const fc_s = try check2dBf16(fc_t, H, tap_w);
            d.fc = try packOrCopyLinear(&d, &.{.{ .src = fc_s, .n = H }}, H, tap_w, opts.bf16_weights);
        }

        // 3. Transformer layer linear weights
        var nb: [128]u8 = undefined;
        for (0..cfg.num_layers) |li| {
            const qs = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.q_proj.weight"), Q, H);
            const ks = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.k_proj.weight"), KV, H);
            const vs = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.v_proj.weight"), KV, H);
            const os = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.o_proj.weight"), H, Q);
            const gs = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "mlp.gate_proj.weight"), I, H);
            const us = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "mlp.up_proj.weight"), I, H);
            const dns = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "mlp.down_proj.weight"), H, I);

            d.layers[li].qkv = try packOrCopyLinear(&d, &.{
                .{ .src = qs, .n = Q },
                .{ .src = ks, .n = KV },
                .{ .src = vs, .n = KV },
            }, Q + 2 * KV, H, opts.bf16_weights);
            d.layers[li].kv_ctx = try packOrCopyLinear(&d, &.{
                .{ .src = ks, .n = KV },
                .{ .src = vs, .n = KV },
            }, 2 * KV, H, opts.bf16_weights);
            d.layers[li].o_proj = try packOrCopyLinear(&d, &.{.{ .src = os, .n = H }}, H, Q, opts.bf16_weights);
            d.layers[li].gate_up = try packOrCopyLinear(&d, &.{
                .{ .src = gs, .n = I },
                .{ .src = us, .n = I },
            }, 2 * I, H, opts.bf16_weights);
            d.layers[li].down = try packOrCopyLinear(&d, &.{.{ .src = dns, .n = H }}, H, I, opts.bf16_weights);
        }

        // 4. Optional VanillaMarkov head and confidence head
        if (cfg.markov_rank > 0) {
            if (ckpt.getOptional("markov_head.markov_w1.weight")) |mw1| {
                const mw2 = try ckpt.get("markov_head.markov_w2.weight");
                const m_elems = @as(usize, cfg.vocab_size) * cfg.markov_rank;
                _ = try check2dBf16(mw1, cfg.vocab_size, cfg.markov_rank);
                _ = try check2dBf16(mw2, cfg.vocab_size, cfg.markov_rank);
                const mbuf = try d.allocBuf(align64(m_elems * 2) * 2);
                var moff: usize = 0;
                d.markov_w1 = try copyBf16Checked(mbuf, &moff, mw1, m_elems);
                d.markov_w2 = try copyBf16Checked(mbuf, &moff, mw2, m_elems);
            }
        }
        if (cfg.enable_confidence_head) {
            if (ckpt.getOptional("confidence_head.proj.weight")) |cw| {
                const exp_w = H + (if (cfg.confidence_head_with_markov) @as(usize, cfg.markov_rank) else 0);
                _ = try check2dBf16(cw, 1, exp_w);
                const cbuf = try d.allocBuf(align64(exp_w * 2));
                var coff: usize = 0;
                d.conf_weight = try copyBf16Checked(cbuf, &coff, cw, exp_w);
                if (ckpt.getOptional("confidence_head.proj.bias")) |cb| {
                    if (cb.dtype == .bf16 and cb.bytes.len >= 2) {
                        const u = std.mem.readInt(u16, cb.bytes[0..2], .little);
                        d.conf_bias = @bitCast(@as(u32, u) << 16);
                    } else if (cb.dtype == .f32 and cb.bytes.len >= 4) {
                        d.conf_bias = std.mem.bytesToValue(f32, cb.bytes[0..4]);
                    }
                }
            }
        }

        // 5. Scratch & ring buffers
        const B: usize = cfg.block_size;
        const max_ctx: usize = ErgoDspark.max_ctx_batch;
        const max_groups: usize = @max(@max(tap_w, @max(Q, I)), H) / 64;
        const proj_max: usize = @max(Q + 2 * KV, 2 * I);
        const chunks: usize = (cfg.vocab_size + 1023) / 1024;

        d.ring_buf = try d.allocBuf(max_ctx * tap_w * 2);
        d.tokens_buf = try d.allocBuf(B * 4);
        d.h_buf = try d.allocBuf(B * H * 2);
        d.normed_buf = try d.allocBuf(B * H * 2);
        d.ctx_h_buf = try d.allocBuf(max_ctx * H * 2);
        d.ctx_normed_buf = try d.allocBuf(max_ctx * H * 2);
        d.ctx_kv_buf = try d.allocBuf(@as(usize, cfg.num_layers) * 2 * @as(usize, ring_sz) * KV * 2);
        d.sums_buf = try d.allocBuf(max_groups * ErgoDspark.sums_stride * 4);
        d.ctx_sums_buf = try d.allocBuf(max_groups * ErgoDspark.sums_stride * 4);
        d.proj_big_buf = try d.allocBuf(@max(B * proj_max, max_ctx * 2 * KV) * 2);
        d.delta_buf = try d.allocBuf(B * H * 2);
        d.act_buf = try d.allocBuf(B * @max(Q, I) * 2);
        d.q_block_buf = try d.allocBuf(B * Q * 2);
        d.k_block_buf = try d.allocBuf(B * KV * 2);
        d.v_block_buf = try d.allocBuf(B * KV * 2);
        d.inv_freq_buf = try d.allocBuf((cfg.head_dim / 2) * 4);
        d.logits_buf = try d.allocBuf(B * cfg.vocab_size * 2);
        d.argmax_val_buf = try d.allocBuf(B * chunks * 4);
        d.argmax_idx_buf = try d.allocBuf(B * chunks * 4);
        d.out_tok_buf = try d.allocBuf((B + 1) * 4);
        d.out_val_buf = try d.allocBuf(B * 4);
        d.conf_out_buf = try d.allocBuf(B * 4);

        const inv_f = d.inv_freq_buf.slice(f32, cfg.head_dim / 2);
        for (0..cfg.head_dim / 2) |i| {
            const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(cfg.head_dim));
            inv_f[i] = @floatCast(1.0 / std.math.pow(f64, cfg.rope_theta, exp_arg));
        }
        ctx.commitResidency();
        // Sync target Ergo tap schedule to the drafter's config
        target.ergo_tap_layers = cfg.target_layer_ids;
        target.ergo_tap_count = cfg.num_target_taps;
        return d;
    }
};

test "ergo_dspark_init: failed init preserves target taps" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json =
        "{\"hidden_size\":8192,\"intermediate_size\":16384,\"num_hidden_layers\":5," ++
        "\"num_attention_heads\":64,\"num_key_value_heads\":8,\"vocab_size\":262144," ++
        "\"dflash_config\":{\"target_layer_ids\":[1,16,31,46,61]}}";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg_json });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    var target: Model = undefined;
    target.c = std.mem.zeroInit(owner_mod.cfg_mod.ModelConfig, .{
        .arch = .ergo,
        .hidden_size = 8192,
        .intermediate_size = 16384,
        .num_layers = 64,
        .vocab_size = 262144,
        .num_heads = 64,
        .num_kv_heads = 8,
        .head_dim = 128,
    });
    var tap_backing: [16]u8 = @splat(0);
    target.taps_buf = .{
        .id = @ptrFromInt(0x10),
        .gpu_addr = 0,
        .ptr = &tap_backing,
        .len = tap_backing.len,
    };
    const old_layers = [5]u32{ 0, 2, 4, 6, 8 };
    target.ergo_tap_layers = old_layers;
    target.ergo_tap_count = 2;

    var ctx: mtl.Context = undefined;
    try std.testing.expectError(error.FileNotFound, Methods.init(a, &ctx, &target, dir, .{}));
    try std.testing.expectEqual(old_layers, target.ergo_tap_layers);
    try std.testing.expectEqual(@as(usize, 2), target.ergo_tap_count);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
    try std.testing.expectError(error.InvalidCheckpoint, Methods.init(a, &ctx, &target, dir, .{}));
    try std.testing.expectEqual(old_layers, target.ergo_tap_layers);
    try std.testing.expectEqual(@as(usize, 2), target.ergo_tap_count);
}

test "ergo_dspark_init: head widths past u32 refuse before the checkpoint opens" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    var target: Model = undefined;
    target.c = std.mem.zeroInit(owner_mod.cfg_mod.ModelConfig, .{
        .arch = .ergo,
        .hidden_size = 8192,
        .intermediate_size = 16384,
        .num_layers = 64,
        .vocab_size = 262144,
    });
    var tap_backing: [16]u8 = @splat(0);
    target.taps_buf = .{ .id = @ptrFromInt(0x10), .gpu_addr = 0, .ptr = &tap_backing, .len = tap_backing.len };
    var ctx: mtl.Context = undefined;
    const heads = [_][2]u32{ .{ 33554432, 8 }, .{ 16777216, 8388608 } };
    for (heads) |h| {
        var buf: [320]u8 = undefined;
        const cfg_json = try std.fmt.bufPrint(&buf, "{{\"hidden_size\":8192,\"intermediate_size\":16384," ++
            "\"num_hidden_layers\":5,\"num_attention_heads\":{d},\"num_key_value_heads\":{d}," ++
            "\"vocab_size\":262144,\"dflash_config\":{{\"target_layer_ids\":[1,16,31,46,61]}}}}", .{ h[0], h[1] });
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg_json });
        try std.testing.expectError(error.InvalidHeadGeometry, Methods.init(a, &ctx, &target, dir, .{}));
    }
}
