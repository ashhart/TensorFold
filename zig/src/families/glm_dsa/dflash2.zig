//! Metal DFlash2 speculative drafter for GLM-5.3 (incoai/GLM-5.3-DFlash2: 6 layers, block_size=8, 6 taps).
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const ly = @import("layer.zig");
const w_exl3 = @import("weights_exl3.zig");
const dt = @import("dflash2_types.zig");
const pack = ex.pack;
const Ref = kn.Ref;

pub const tap_count = dt.tap_count;
pub const tap_ids = dt.tap_ids;
pub const num_layers = dt.num_layers;
pub const max_block = dt.max_block;
pub const max_drafts = dt.max_drafts;
pub const window_cap = dt.window_cap;
pub const conv_group = dt.conv_group;
pub const mask_token_id = dt.mask_token_id;
pub const sel_rank = dt.sel_rank;
pub const sel_topk = dt.sel_topk;
pub const heads = dt.heads;
pub const kv_heads = dt.kv_heads;
pub const head_dim = dt.head_dim;
pub const hidden = dt.hidden;
pub const inter = dt.inter;
pub const rope_theta = dt.rope_theta;
pub const rms_eps = dt.rms_eps;
pub const max_absorb_chunk = dt.max_absorb_chunk;
pub const tapSlot = dt.tapSlot;
pub const SlotState = dt.SlotState;

const Df2TapArgs = dt.Df2TapArgs;
const Df2NormArgs = dt.Df2NormArgs;
const Df2ConvArgs = dt.Df2ConvArgs;
const Df2KvArgs = dt.Df2KvArgs;
const Df2QkvArgs = dt.Df2QkvArgs;
const Df2AttnArgs = dt.Df2AttnArgs;
const Df2Top16Args = dt.Df2Top16Args;
const Pipes = dt.Pipes;
const Layer = dt.Layer;

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    pipes: Pipes,
    /// Shared pack holding fc, hidden_norm, final norm, and candidate_selector.hidden_projection.
    head_k: gpu.Packed,
    // 0 = fc [6144, 36864], 1 = hidden_projection [256, 6144]
    head_groups: [2]gpu.Groups,
    hidden_norm: u64,
    final_norm: u64,
    layers: [num_layers]Layer,
    /// CPU-resident BF16 selector codebooks [vocab, 256] for 20-us path tracing.
    pred_cb: []u16,
    succ_cb: []u16,
    vocab: u32,
    /// Per-stream KV rings.
    slots: []SlotState,
    /// Decode-window tap capture buffer [max_rows, 6 * 6144] f32.
    win_taps: mtl.Buffer,
    /// Prompt-chunk tap capture buffer [prompt_rows, 6 * 6144] f32.
    prompt_taps: mtl.Buffer,
    /// Shared working scratch for absorb & block forward.
    ids: mtl.Buffer,
    h: mtl.Buffer,
    xn: mtl.Buffer,
    dyn: mtl.Buffer,
    inp: mtl.Buffer,
    q_raw: mtl.Buffer,
    k_raw: mtl.Buffer,
    v_raw: mtl.Buffer,
    q_bf: mtl.Buffer,
    k_bf: mtl.Buffer,
    v_bf: mtl.Buffer,
    att_part: mtl.Buffer,
    att: mtl.Buffer,
    o_raw: mtl.Buffer,
    gu: mtl.Buffer,
    act: mtl.Buffer,
    ctx_h: mtl.Buffer,
    ctx_k: mtl.Buffer,
    ctx_v: mtl.Buffer,
    sel_proj: mtl.Buffer,
    top_ids: mtl.Buffer,
    top_vals: mtl.Buffer,
    bytes: u64 = 0,
    last_ms: f64 = 0,

    fn drafterQuantMode() w_exl3.CoreQuant {
        const v = platform.c.getenv("GLM_DRAFTER_QUANT") orelse return .int4;
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "fp8")) return .fp8;
        return .int4;
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, vocab: u32, streams: u32) !*Drafter {
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.gpa = gpa;
        d.vocab = vocab;
        d.bytes = 0;
        d.last_ms = 0;
        d.pipes = try Pipes.load(device);
        errdefer d.pipes.deinit();

        var ck = try w_exl3.ShardReader.open(gpa, io, dir);
        defer ck.deinit();
        const mode = drafterQuantMode();
        const fc_mode: w_exl3.CoreQuant = if (mode == .bf16) .bf16 else .fp8;

        // 1. Shared head tensors: fc, hidden_norm, norm, candidate_selector.hidden_projection
        {
            var p = pack.Pack.init(gpa);
            defer p.deinit();
            const fc_loc = try ck.expect("fc.weight", .bf16, &.{ hidden, tap_count * hidden });
            const fc = try w_exl3.putQuantRows(&p, &ck, fc_loc, hidden, tap_count * hidden, 0, fc_mode);
            const proj_loc = try ck.expect("candidate_selector.hidden_projection.weight", .bf16, &.{ sel_rank, hidden });
            const hproj = try w_exl3.putQuantRows(&p, &ck, proj_loc, sel_rank, hidden, 0, .fp8);
            d.hidden_norm = try w_exl3.putFromReader(&p, &ck, try ck.expect("hidden_norm.weight", .bf16, &.{hidden}));
            d.final_norm = try w_exl3.putFromReader(&p, &ck, try ck.expect("norm.weight", .bf16, &.{hidden}));
            const ranges = [2]pack.Range{
                .{ .lo = fc.job, .hi = fc.job + 1 },
                .{ .lo = hproj.job, .hi = hproj.job + 1 },
            };
            d.head_k = try gpu.Packed.init(gpa, device, &p, &ranges, &d.head_groups);
            d.bytes += d.head_k.bytes.length();
        }
        errdefer d.head_k.deinit(gpa);

        // 2. Six DFlash2 transformer layers
        var loaded_layers: usize = 0;
        errdefer for (d.layers[0..loaded_layers]) |*l| l.deinit(gpa);
        for (0..num_layers) |li| {
            var p = pack.Pack.init(gpa);
            defer p.deinit();
            var buf: [256]u8 = undefined;
            const getT = struct {
                fn f(r: *const w_exl3.ShardReader, b: *[256]u8, i: usize, sfx: []const u8) !w_exl3.TensorLoc {
                    const name = try std.fmt.bufPrint(b, "layers.{d}.{s}", .{ i, sfx });
                    return r.get(name);
                }
            }.f;
            const q_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "self_attn.q_proj.weight"), heads * head_dim, hidden, 0, mode);
            const k_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "self_attn.k_proj.weight"), kv_heads * head_dim, hidden, 0, mode);
            const v_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "self_attn.v_proj.weight"), kv_heads * head_dim, hidden, 0, mode);
            const o_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "self_attn.o_proj.weight"), hidden, heads * head_dim, 0, mode);
            const acp_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "attention_conv.kernel_projection.weight"), 4 * (hidden / conv_group), hidden, 0, .fp8);
            const mcp_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "mlp_conv.kernel_projection.weight"), 4 * (hidden / conv_group), hidden, 0, .fp8);
            const gate_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "mlp.gate_proj.weight"), inter, hidden, 0, mode);
            const up_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "mlp.up_proj.weight"), inter, hidden, 0, mode);
            const down_r = try w_exl3.putQuantRows(&p, &ck, try getT(&ck, &buf, li, "mlp.down_proj.weight"), hidden, inter, 0, mode);

            var l: Layer = undefined;
            l.in_norm = try w_exl3.putFromReader(&p, &ck, try getT(&ck, &buf, li, "input_layernorm.weight"));
            l.post_norm = try w_exl3.putFromReader(&p, &ck, try getT(&ck, &buf, li, "post_attention_layernorm.weight"));
            l.q_norm = try w_exl3.putFromReader(&p, &ck, try getT(&ck, &buf, li, "self_attn.q_norm.weight"));
            l.k_norm = try w_exl3.putFromReader(&p, &ck, try getT(&ck, &buf, li, "self_attn.k_norm.weight"));
            l.attn_conv_base = try w_exl3.putFromReader(&p, &ck, try getT(&ck, &buf, li, "attention_conv.base_kernel"));
            l.mlp_conv_base = try w_exl3.putFromReader(&p, &ck, try getT(&ck, &buf, li, "mlp_conv.base_kernel"));
            const ranges = [9]pack.Range{
                .{ .lo = q_r.job, .hi = q_r.job + 1 },
                .{ .lo = k_r.job, .hi = k_r.job + 1 },
                .{ .lo = v_r.job, .hi = v_r.job + 1 },
                .{ .lo = o_r.job, .hi = o_r.job + 1 },
                .{ .lo = acp_r.job, .hi = acp_r.job + 1 },
                .{ .lo = mcp_r.job, .hi = mcp_r.job + 1 },
                .{ .lo = gate_r.job, .hi = gate_r.job + 1 },
                .{ .lo = up_r.job, .hi = up_r.job + 1 },
                .{ .lo = down_r.job, .hi = down_r.job + 1 },
            };
            l.k = try gpu.Packed.init(gpa, device, &p, &ranges, &l.groups);
            d.layers[li] = l;
            d.bytes += l.k.bytes.length();
            loaded_layers += 1;
        }

        // 3. CPU selector codebooks [vocab, 256] BF16
        const cb_elems = @as(usize, vocab) * sel_rank;
        d.pred_cb = try gpa.alloc(u16, cb_elems);
        errdefer gpa.free(d.pred_cb);
        d.succ_cb = try gpa.alloc(u16, cb_elems);
        errdefer gpa.free(d.succ_cb);
        try ck.readInto(try ck.expect("candidate_selector.predecessor_codebook", .bf16, &.{ vocab, sel_rank }), std.mem.sliceAsBytes(d.pred_cb));
        try ck.readInto(try ck.expect("candidate_selector.successor_codebook", .bf16, &.{ vocab, sel_rank }), std.mem.sliceAsBytes(d.succ_cb));
        ck.evictTouched();

        // 4. Per-slot KV rings
        d.slots = try gpa.alloc(SlotState, streams);
        errdefer gpa.free(d.slots);
        var made_slots: usize = 0;
        errdefer for (d.slots[0..made_slots]) |*s| s.deinit();
        for (d.slots) |*s| {
            s.* = try SlotState.init(device);
            d.bytes += num_layers * 2 * @as(u64, window_cap) * kv_heads * head_dim * 2;
            made_slots += 1;
        }

        // 5. Shared scratch buffers (sized for gpu.max_rows=16 so 2 concurrent streams batch in one pass)
        const max_chunks: usize = (window_cap + max_block + 127) / 128;
        const B: usize = gpu.max_rows;
        const A: usize = max_absorb_chunk;
        const S: usize = streams;
        const sizes = .{
            .{ &d.win_taps, @as(usize, gpu.max_rows) * tap_count * hidden * 4 },
            .{ &d.prompt_taps, @as(usize, gpu.prompt_rows) * tap_count * hidden * 4 },
            .{ &d.ids, @max(S * max_block, B) * 4 },
            .{ &d.h, B * hidden * 4 },
            .{ &d.xn, B * hidden * 4 },
            .{ &d.dyn, B * 4 * (hidden / conv_group) * 4 },
            .{ &d.inp, B * hidden * 4 },
            .{ &d.q_raw, B * heads * head_dim * 4 },
            .{ &d.k_raw, B * kv_heads * head_dim * 4 },
            .{ &d.v_raw, B * kv_heads * head_dim * 4 },
            .{ &d.q_bf, B * heads * head_dim * 2 },
            .{ &d.k_bf, B * kv_heads * head_dim * 2 },
            .{ &d.v_bf, B * kv_heads * head_dim * 2 },
            .{ &d.att_part, B * heads * max_chunks * 130 * 4 },
            .{ &d.att, B * heads * head_dim * 4 },
            .{ &d.o_raw, B * hidden * 4 },
            .{ &d.gu, B * 2 * inter * 4 },
            .{ &d.act, B * inter * 4 },
            .{ &d.ctx_h, A * hidden * 4 },
            .{ &d.ctx_k, A * kv_heads * head_dim * 4 },
            .{ &d.ctx_v, A * kv_heads * head_dim * 4 },
            .{ &d.sel_proj, @max(S * max_block, B) * sel_rank * 4 },
            .{ &d.top_ids, @max(S * max_block, B) * sel_topk * 4 },
            .{ &d.top_vals, @max(S * max_block, B) * sel_topk * 4 },
        };
        inline for (sizes) |entry| {
            entry[0].* = try device.buffer(@max(entry[1], 16), mtl.ResourceOptions.shared);
            d.bytes += entry[0].*.length();
        }

        std.log.info("glm_dsa (DFlash2): loaded {s} ({s} linears, {d:.2} GiB GPU + {d:.0} MiB CPU codebooks, {d} streams)", .{ dir, @tagName(mode), @as(f64, @floatFromInt(d.bytes)) / (1 << 30), @as(f64, @floatFromInt(cb_elems * 4)) / (1 << 20), streams });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.pipes.deinit();
        d.head_k.deinit(d.gpa);
        for (&d.layers) |*l| l.deinit(d.gpa);
        d.gpa.free(d.pred_cb);
        d.gpa.free(d.succ_cb);
        for (d.slots) |*s| s.deinit();
        d.gpa.free(d.slots);
        inline for (.{ d.win_taps, d.prompt_taps, d.ids, d.h, d.xn, d.dyn, d.inp, d.q_raw, d.k_raw, d.v_raw, d.q_bf, d.k_bf, d.v_bf, d.att_part, d.att, d.o_raw, d.gu, d.act, d.ctx_h, d.ctx_k, d.ctx_v, d.sel_proj, d.top_ids, d.top_vals }) |b| b.deinit();
        d.gpa.destroy(d);
    }

    pub fn appendResidency(d: *const Drafter, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try mtl.resident.fields.append(gpa, list, &d.head_k);
        for (&d.layers) |*l| try mtl.resident.fields.append(gpa, list, &l.k);
        for (d.slots) |*s| {
            for (s.k_rings) |b| try list.append(gpa, b);
            for (s.v_rings) |b| try list.append(gpa, b);
        }
        inline for (.{ d.win_taps, d.prompt_taps, d.ids, d.h, d.xn, d.dyn, d.inp, d.q_raw, d.k_raw, d.v_raw, d.q_bf, d.k_bf, d.v_bf, d.att_part, d.att, d.o_raw, d.gu, d.act, d.ctx_h, d.ctx_k, d.ctx_v, d.sel_proj, d.top_ids, d.top_vals }) |b| {
            try list.append(gpa, b);
        }
    }

    /// Capture layer `layer_idx`'s residual output into `tap_buf` if it is one of the 6 DFlash2 tap layers.
    pub fn captureTap(d: *const Drafter, e: mtl.ComputeEncoder, layer_idx: usize, h: Ref, tap_buf: mtl.Buffer, rows: u32) void {
        const slot = tapSlot(layer_idx) orelse return;
        e.setPipeline(d.pipes.tap_capture);
        e.setBuffer(h.buf, h.off, 0);
        e.setBuffer(tap_buf, 0, 1);
        e.setValue(Df2TapArgs{ .rows = rows, .hidden = hidden, .tap_idx = slot, .tap_count = tap_count }, 2);
        e.dispatchGroups(.{ .width = hidden / 256, .height = rows }, .{ .width = 256 });
    }

    fn rmsNorm(d: *const Drafter, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows: u32) void {
        e.setPipeline(d.pipes.rms_norm);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(Df2NormArgs{ .rows = rows, .width = hidden, .eps = rms_eps }, 3);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    }

    fn conv2(d: *const Drafter, e: mtl.ComputeEncoder, x: Ref, dyn: Ref, base: Ref, res: ?Ref, out: Ref, rows: u32, block: u32, branch: u32) void {
        e.setPipeline(d.pipes.conv2);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(dyn.buf, dyn.off, 1);
        e.setBuffer(base.buf, base.off, 2);
        const rr = res orelse x;
        e.setBuffer(rr.buf, rr.off, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setValue(Df2ConvArgs{ .rows = rows, .width = hidden, .group = conv_group, .block = block, .branch = branch, .has_res = @intFromBool(res != null) }, 5);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
    }

    fn projectRows(K: *const ly.Kernels, e: mtl.ComputeEncoder, x: Ref, k: *const gpu.Packed, g: gpu.Groups, y: Ref, rows: u32, x_stride: usize, y_stride: usize) !void {
        if (rows <= 16) {
            try ly.projectDense(K, e, x, k, g, y, rows, x_stride, y_stride, true);
        } else if (K.k.dense_m5_prompt != null and @import("sys").c.getenv("GLM_DENSE_LEGACY") == null) {
            kn.denseM5Prompt(&K.k, e, x, k.dense(g), y, rows, x_stride, y_stride, true);
        } else {
            try ly.pp.encodeDense(&K.pp, e, x, k.dense(g), y, rows, x_stride, y_stride, true);
        }
    }

    /// Absorb `total_rows` tapped rows from `taps_buf` at `pos0` into `slot_idx`'s KV rings.
    pub fn encodeAbsorb(d: *Drafter, e: mtl.ComputeEncoder, K: *const ly.Kernels, slot_idx: u32, taps_buf: mtl.Buffer, taps_row_off: u32, pos0: u64, total_rows: u32) !void {
        if (total_rows == 0) return;
        const st = &d.slots[slot_idx];
        const tap_stride: usize = tap_count * hidden;
        var done: u32 = 0;
        while (done < total_rows) {
            const n: u32 = @min(max_absorb_chunk, total_rows - done);
            const t_ref: Ref = .{ .buf = taps_buf, .off = @as(usize, taps_row_off + done) * tap_stride * 4 };
            // Project fc into d.ctx_h then apply hidden_norm in-place (each lane writes its own element after reduce).
            try projectRows(K, e, t_ref, &d.head_k, d.head_groups[0], .{ .buf = d.ctx_h }, n, tap_stride, hidden);
            e.barrier();
            d.rmsNorm(e, .{ .buf = d.ctx_h }, d.head_k.at(d.hidden_norm), .{ .buf = d.ctx_h }, n);
            e.barrier();
            for (&d.layers, 0..) |*L, li| {
                try projectRows(K, e, .{ .buf = d.ctx_h }, &L.k, L.groups[Layer.k_g], .{ .buf = d.ctx_k }, n, hidden, kv_heads * head_dim);
                try projectRows(K, e, .{ .buf = d.ctx_h }, &L.k, L.groups[Layer.v_g], .{ .buf = d.ctx_v }, n, hidden, kv_heads * head_dim);
                e.barrier();
                e.setPipeline(d.pipes.kv_append);
                e.setBuffer(d.ctx_k, 0, 0);
                e.setBuffer(d.ctx_v, 0, 1);
                e.setBuffer(L.k.bytes, L.k_norm, 2);
                e.setBuffer(st.k_rings[li], 0, 3);
                e.setBuffer(st.v_rings[li], 0, 4);
                e.setValue(Df2KvArgs{ .rows = n, .kv_heads = kv_heads, .dim = head_dim, .ring = window_cap, .pos0 = pos0 + done, .eps = rms_eps, .theta = rope_theta }, 5);
                e.dispatchGroups(.{ .width = kv_heads, .height = n }, .{ .width = 32 });
                e.barrier();
            }
            done += n;
        }
        const new_end = pos0 + total_rows;
        if (st.ctx_end != pos0) {
            st.ctx_begin = pos0;
        }
        st.ctx_end = new_end;
        const min_begin = new_end -| (@as(u64, window_cap) - 1);
        if (st.ctx_begin < min_begin) st.ctx_begin = min_begin;
    }

    /// Encode a batch of 1..N streams (sum of blocks <= 16) in a single pass through all 6 DFlash2 layers and lm_head.
    pub fn encodeProposeBatch(
        d: *Drafter,
        e: mtl.ComputeEncoder,
        m: *const @import("model.zig").Model,
        slots: []const u32,
        anchors: []const u32,
        depths: []const u32,
        depth_offs: []u32,
    ) !void {
        const n_req = slots.len;
        if (n_req == 0) return;
        var row_offs: [gpu.max_rows]u32 = undefined;
        var blocks: [gpu.max_rows]u32 = undefined;
        var total_rows: u32 = 0;
        var total_depth: u32 = 0;
        const ids_all = d.ids.slice(u32, @max(d.slots.len * max_block, gpu.max_rows));
        for (0..n_req) |k| {
            const blk = depths[k] + 1;
            std.debug.assert(blk >= 2 and blk <= max_block);
            row_offs[k] = total_rows;
            blocks[k] = blk;
            depth_offs[k] = total_depth;
            ids_all[total_rows] = anchors[k];
            for (1..blk) |i| ids_all[total_rows + i] = mask_token_id;
            total_rows += blk;
            total_depth += depths[k];
        }
        std.debug.assert(total_rows <= gpu.max_rows);

        m.embedTokens(e, .{ .buf = d.ids }, .{ .buf = d.h }, total_rows);
        e.barrier();

        const max_chunks: usize = (window_cap + max_block + 127) / 128;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const dyn_w: usize = 4 * (hidden / conv_group);

        for (&d.layers, 0..) |*L, li| {
            // 1. Attention block (dense projections shared across all streams)
            d.rmsNorm(e, .{ .buf = d.h }, L.k.at(L.in_norm), .{ .buf = d.xn }, total_rows);
            e.barrier();
            try ly.projectDense(&m.K, e, .{ .buf = d.xn }, &L.k, L.groups[Layer.acp_g], .{ .buf = d.dyn }, total_rows, hidden, dyn_w, true);
            e.barrier();
            for (0..n_req) |k| {
                const ro: usize = row_offs[k];
                d.conv2(e, .{ .buf = d.xn, .off = ro * hidden * 4 }, .{ .buf = d.dyn, .off = ro * dyn_w * 4 }, L.k.at(L.attn_conv_base), null, .{ .buf = d.inp, .off = ro * hidden * 4 }, blocks[k], blocks[k], 0);
            }
            e.barrier();
            try ly.projectDense(&m.K, e, .{ .buf = d.inp }, &L.k, L.groups[Layer.q_g], .{ .buf = d.q_raw }, total_rows, hidden, heads * head_dim, true);
            try ly.projectDense(&m.K, e, .{ .buf = d.inp }, &L.k, L.groups[Layer.k_g], .{ .buf = d.k_raw }, total_rows, hidden, kv_heads * head_dim, true);
            try ly.projectDense(&m.K, e, .{ .buf = d.inp }, &L.k, L.groups[Layer.v_g], .{ .buf = d.v_raw }, total_rows, hidden, kv_heads * head_dim, true);
            e.barrier();

            for (0..n_req) |k| {
                const ro: usize = row_offs[k];
                const st = &d.slots[slots[k]];
                e.setPipeline(d.pipes.qkv_prep);
                e.setBuffer(d.q_raw, ro * heads * head_dim * 4, 0);
                e.setBuffer(d.k_raw, ro * kv_heads * head_dim * 4, 1);
                e.setBuffer(d.v_raw, ro * kv_heads * head_dim * 4, 2);
                e.setBuffer(L.k.bytes, L.q_norm, 3);
                e.setBuffer(L.k.bytes, L.k_norm, 4);
                e.setBuffer(d.q_bf, ro * heads * head_dim * 2, 5);
                e.setBuffer(d.k_bf, ro * kv_heads * head_dim * 2, 6);
                e.setBuffer(d.v_bf, ro * kv_heads * head_dim * 2, 7);
                e.setValue(Df2QkvArgs{ .rows = blocks[k], .heads = heads, .kv_heads = kv_heads, .dim = head_dim, .pos0 = st.ctx_end, .eps = rms_eps, .theta = rope_theta }, 8);
                e.dispatchGroups(.{ .width = heads + kv_heads, .height = blocks[k] }, .{ .width = 32 });
            }
            e.barrier();

            for (0..n_req) |k| {
                const ro: usize = row_offs[k];
                const st = &d.slots[slots[k]];
                const ctx_len: u32 = @intCast(st.ctx_end - st.ctx_begin);
                const chunks: u32 = (ctx_len + blocks[k] + 127) / 128;
                const aa = Df2AttnArgs{
                    .rows = blocks[k],
                    .heads = heads,
                    .kv_heads = kv_heads,
                    .dim = head_dim,
                    .block = blocks[k],
                    .window = window_cap,
                    .ring = window_cap,
                    .chunks = chunks,
                    .ctx_begin = st.ctx_begin,
                    .ctx_end = st.ctx_end,
                    .pos0 = st.ctx_end,
                    .scale = attn_scale,
                };
                e.setPipeline(d.pipes.attend);
                e.setBuffer(d.q_bf, ro * heads * head_dim * 2, 0);
                e.setBuffer(st.k_rings[li], 0, 1);
                e.setBuffer(st.v_rings[li], 0, 2);
                e.setBuffer(d.k_bf, ro * kv_heads * head_dim * 2, 3);
                e.setBuffer(d.v_bf, ro * kv_heads * head_dim * 2, 4);
                e.setBuffer(d.att_part, ro * heads * max_chunks * 130 * 4, 5);
                e.setValue(aa, 6);
                e.dispatchGroups(.{ .width = kv_heads, .height = blocks[k], .depth = chunks }, .{ .width = 256 });
            }
            e.barrier();

            for (0..n_req) |k| {
                const ro: usize = row_offs[k];
                const st = &d.slots[slots[k]];
                const ctx_len: u32 = @intCast(st.ctx_end - st.ctx_begin);
                const chunks: u32 = (ctx_len + blocks[k] + 127) / 128;
                const aa = Df2AttnArgs{
                    .rows = blocks[k],
                    .heads = heads,
                    .kv_heads = kv_heads,
                    .dim = head_dim,
                    .block = blocks[k],
                    .window = window_cap,
                    .ring = window_cap,
                    .chunks = chunks,
                    .ctx_begin = st.ctx_begin,
                    .ctx_end = st.ctx_end,
                    .pos0 = st.ctx_end,
                    .scale = attn_scale,
                };
                e.setPipeline(d.pipes.attend_merge);
                e.setBuffer(d.att_part, ro * heads * max_chunks * 130 * 4, 0);
                e.setBuffer(d.att, ro * heads * head_dim * 4, 1);
                e.setValue(aa, 2);
                e.dispatchGroups(.{ .width = heads, .height = blocks[k] }, .{ .width = head_dim });
            }
            e.barrier();

            try ly.projectDense(&m.K, e, .{ .buf = d.att }, &L.k, L.groups[Layer.o_g], .{ .buf = d.o_raw }, total_rows, heads * head_dim, hidden, true);
            e.barrier();
            for (0..n_req) |k| {
                const ro: usize = row_offs[k];
                d.conv2(e, .{ .buf = d.o_raw, .off = ro * hidden * 4 }, .{ .buf = d.dyn, .off = ro * dyn_w * 4 }, L.k.at(L.attn_conv_base), .{ .buf = d.h, .off = ro * hidden * 4 }, .{ .buf = d.h, .off = ro * hidden * 4 }, blocks[k], blocks[k], 1);
            }
            e.barrier();

            // 2. MLP block (shared across all streams)
            d.rmsNorm(e, .{ .buf = d.h }, L.k.at(L.post_norm), .{ .buf = d.xn }, total_rows);
            e.barrier();
            try ly.projectDense(&m.K, e, .{ .buf = d.xn }, &L.k, L.groups[Layer.mcp_g], .{ .buf = d.dyn }, total_rows, hidden, dyn_w, true);
            e.barrier();
            for (0..n_req) |k| {
                const ro: usize = row_offs[k];
                d.conv2(e, .{ .buf = d.xn, .off = ro * hidden * 4 }, .{ .buf = d.dyn, .off = ro * dyn_w * 4 }, L.k.at(L.mlp_conv_base), null, .{ .buf = d.inp, .off = ro * hidden * 4 }, blocks[k], blocks[k], 0);
            }
            e.barrier();
            try ly.projectDense(&m.K, e, .{ .buf = d.inp }, &L.k, L.groups[Layer.gate_g], .{ .buf = d.gu }, total_rows, hidden, 2 * inter, true);
            try ly.projectDense(&m.K, e, .{ .buf = d.inp }, &L.k, L.groups[Layer.up_g], .{ .buf = d.gu, .off = inter * 4 }, total_rows, hidden, 2 * inter, true);
            e.barrier();
            kn.siluMul(&m.K.k, e, .{ .buf = d.gu }, .{ .width = inter, .x_stride = 2 * inter, .y_stride = inter }, .{ .buf = d.act }, total_rows);
            e.barrier();
            try ly.projectDense(&m.K, e, .{ .buf = d.act }, &L.k, L.groups[Layer.down_g], .{ .buf = d.o_raw }, total_rows, inter, hidden, true);
            e.barrier();
            for (0..n_req) |k| {
                const ro: usize = row_offs[k];
                d.conv2(e, .{ .buf = d.o_raw, .off = ro * hidden * 4 }, .{ .buf = d.dyn, .off = ro * dyn_w * 4 }, L.k.at(L.mlp_conv_base), .{ .buf = d.h, .off = ro * hidden * 4 }, .{ .buf = d.h, .off = ro * hidden * 4 }, blocks[k], blocks[k], 1);
            }
            e.barrier();
        }

        // Final norm on each stream's mask rows -> packed contiguously in d.xn[0..total_depth)
        for (0..n_req) |k| {
            const mask_h: Ref = .{ .buf = d.h, .off = @as(usize, row_offs[k] + 1) * hidden * 4 };
            const dst_xn: Ref = .{ .buf = d.xn, .off = @as(usize, depth_offs[k]) * hidden * 4 };
            d.rmsNorm(e, mask_h, d.head_k.at(d.final_norm), dst_xn, depths[k]);
        }
        e.barrier();

        // Target lm_head + selector hidden_projection over all streams' mask rows in one weight read
        const v = &m.vocab;
        const n_vocab = v.part[1] - v.part[0];
        try ly.projectDense(&m.K, e, .{ .buf = d.xn }, &v.k, v.groups[0], .{ .buf = m.logits }, total_depth, hidden, n_vocab, true);
        try ly.projectDense(&m.K, e, .{ .buf = d.xn }, &d.head_k, d.head_groups[1], .{ .buf = d.sel_proj }, total_depth, hidden, sel_rank, true);
        e.barrier();

        e.setPipeline(d.pipes.top16);
        e.setBuffer(m.logits, 0, 0);
        e.setBuffer(d.top_ids, 0, 1);
        e.setBuffer(d.top_vals, 0, 2);
        e.setValue(Df2Top16Args{ .rows = total_depth, .vocab = n_vocab }, 3);
        e.dispatchGroups(.{ .width = total_depth }, .{ .width = 256 });
        e.barrier();
    }

    inline fn bf16F32(bits: u16) f32 {
        return @bitCast(@as(u32, bits) << 16);
    }

    /// Trace the highest-scoring parent-conditioned linear draft path of length `depth`.
    pub fn selectPath(d: *const Drafter, row_off: u32, anchor: u32, depth: u32, out: []u32, out_probs: ?[]f64) void {
        const cap_rows = @max(d.slots.len * max_block, gpu.max_rows);
        const s_off: usize = row_off;
        const ids = d.top_ids.slice(u32, cap_rows * sel_topk)[s_off * sel_topk ..];
        const vals = d.top_vals.slice(f32, cap_rows * sel_topk)[s_off * sel_topk ..];
        const proj = d.sel_proj.slice(f32, cap_rows * sel_rank)[s_off * sel_rank ..];
        const edge_w: f32 = 0.6;
        var prev: u32 = anchor;
        for (0..depth) |step| {
            const pr = proj[step * sel_rank ..][0..sel_rank];
            const prev_row = d.pred_cb[@as(usize, prev) * sel_rank ..][0..sel_rank];
            var weighted: [sel_rank]f32 = undefined;
            for (0..sel_rank) |r| weighted[r] = bf16F32(prev_row[r]) * pr[r];

            var best_tok: u32 = ids[step * sel_topk];
            var best_score: f32 = -std.math.inf(f32);
            var best_u: f32 = -std.math.inf(f32);
            var max_u: f32 = -std.math.inf(f32);
            for (0..sel_topk) |k| {
                const tok = ids[step * sel_topk + k];
                const u = vals[step * sel_topk + k];
                if (!std.math.isFinite(u)) continue;
                if (u > max_u) max_u = u;
                const succ_row = d.succ_cb[@as(usize, tok) * sel_rank ..][0..sel_rank];
                var dot: f32 = 0.0;
                for (0..sel_rank) |r| dot += weighted[r] * bf16F32(succ_row[r]);
                const sc = u + edge_w * dot;
                if (sc > best_score) {
                    best_score = sc;
                    best_tok = tok;
                    best_u = u;
                }
            }
            out[step] = best_tok;
            if (out_probs) |ps| {
                var sum_exp: f64 = 0.0;
                for (0..sel_topk) |k| {
                    const u = vals[step * sel_topk + k];
                    if (!std.math.isFinite(u)) continue;
                    sum_exp += @exp(@as(f64, u - max_u));
                }
                const p: f64 = if (sum_exp > 0.0 and std.math.isFinite(best_u))
                    std.math.clamp(@exp(@as(f64, best_u - max_u)) / sum_exp, 0.05, 0.98)
                else
                    0.5;
                ps[step] = p;
            }
            prev = best_tok;
        }
    }
};
