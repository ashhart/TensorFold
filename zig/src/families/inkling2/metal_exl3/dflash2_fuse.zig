//! Metal pipelines and encoders for TF_INK_DF2_FUSE_OPS (multi-row Q4 linears, fused ops, batched absorb).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sources = @import("inkling2_exl3_metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const state = @import("state.zig");
const df2_plan = @import("../dflash2_plan.zig");
const df2_tree = @import("../dflash2_tree.zig");
const df2_q8 = @import("dflash2_q8.zig");
pub const plan = @import("../dflash2_fuse_plan.zig");
pub const fast_hold = @import("dflash2_fast_hold.zig");

const dr = lanes.drafter;
const Ref = state.Ref;

const fuse_names = [_][:0]const u8{
    "df_embed_norm",
    "df_embed_fp8_norm",
    "df_conv0_xsum",
    "df_conv1_norm",
    "df_conv1_norm_xsum",
    "df_conv1_norm_trim_xsum",
    "df_silu_xsum",
    "df_merge_vec_xsum",
    "df_merge_vec_batch_xsum",
    "df_walk_batch",
    "df_walk_batch_sample",
    "df_gather_taps_xsum",
    "df_norm16_xsum",
    "df_prep_ctx_batch",
};

const FuseKernel = enum {
    embed_norm,
    embed_fp8_norm,
    conv0_xsum,
    conv1_norm,
    conv1_norm_xsum,
    conv1_norm_trim_xsum,
    silu_xsum,
    merge_vec_xsum,
    merge_vec_batch_xsum,
    walk_batch,
    walk_batch_sample,
    gather_taps_xsum,
    norm16_xsum,
    prep_ctx_batch,
};

const q4_names = [_][:0]const u8{
    "tf_df2_q4_xsum",
    "tf_df2_q4_sk4_r16",
    "tf_df2_q4_sk4_r32",
    "tf_df2_q4_sk4_r64",
    "tf_df2_q4_sk8_r16",
    "tf_df2_q4_sk8_r32",
    "tf_df2_q4_sk8_8kb_r16",
    "tf_df2_q4_sk8_8kb_r32",
    "tf_df2_q4_sk8_8kb_r64",
    "tf_df2_q4_head_r16",
    "tf_df2_q4_head_r32",
    "tf_df2_q4_head_r64",
};

const Q4Kernel = enum {
    xsum,
    sk4_r16,
    sk4_r32,
    sk4_r64,
    sk8_r16,
    sk8_r32,
    sk8_8kb_r16,
    sk8_8kb_r32,
    sk8_8kb_r64,
    head_r16,
    head_r32,
    head_r64,
};

pub const EmbedQuantNormArgs = extern struct {
    rows: u32,
    width: u32,
    eps_emb: f32,
    eps_norm: f32,
    mode: u32,
    halves: u32,
    codebook: u32,
    global: f32,
};

pub const State = struct {
    fuse_pipes: [fuse_names.len]mtl.Pipeline,
    embed_quant_norm: mtl.Pipeline,
    q4_pipes: ?[q4_names.len]mtl.Pipeline = null,
    xs_buf: mtl.Buffer,
    q4_8kb: bool = false,
    fast: ?fast_hold.State = null,

    pub fn load(device: mtl.Device, hidden: u32) !?State {
        return loadWithOpts(device, hidden, false, false);
    }

    pub fn loadWith(device: mtl.Device, hidden: u32, q4_8kb: bool) !?State {
        return loadWithOpts(device, hidden, q4_8kb, false);
    }

    pub fn loadWithOpts(device: mtl.Device, hidden: u32, q4_8kb: bool, fast_on: bool) !?State {
        if (!plan.supportedHidden(hidden)) return null;
        const flib = try mtl.Library.fromSource(device, sources.dflash2_fuse, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer flib.deinit();
        var fuse_pipes: [fuse_names.len]mtl.Pipeline = undefined;
        var fmade: usize = 0;
        errdefer for (fuse_pipes[0..fmade]) |p| p.deinit();
        for (fuse_names, 0..) |name, i| {
            fuse_pipes[i] = try mtl.Pipeline.init(device, flib, name, false);
            fmade += 1;
        }
        var q4_pipes: ?[q4_names.len]mtl.Pipeline = null;
        errdefer if (q4_pipes) |qps| for (qps) |p| p.deinit();
        if (device.tensorUnits()) {
            const qlib = try mtl.Library.fromSource(device, sources.dflash2_q4_wide, mtl.CompileOptions.mlx());
            defer qlib.deinit();
            var qps: [q4_names.len]mtl.Pipeline = undefined;
            var qmade: usize = 0;
            errdefer for (qps[0..qmade]) |p| p.deinit();
            for (q4_names, 0..) |name, i| {
                qps[i] = try mtl.Pipeline.init(device, qlib, name, false);
                qmade += 1;
            }
            q4_pipes = qps;
        }
        const blib = try mtl.Library.fromSource(device, sources.inkling2_dflash2, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer blib.deinit();
        const embed_quant_norm = try mtl.Pipeline.init(device, blib, "df_embed_quant_norm", false);
        errdefer embed_quant_norm.deinit();
        const xs_buf = try device.buffer(plan.xsBufferBytes(), mtl.ResourceOptions.private);
        errdefer xs_buf.deinit();
        const fast = if (fast_on) try fast_hold.State.load(device) else null;
        return .{ .fuse_pipes = fuse_pipes, .embed_quant_norm = embed_quant_norm, .q4_pipes = q4_pipes, .xs_buf = xs_buf, .q4_8kb = q4_8kb, .fast = fast };
    }

    pub fn deinit(s: *State) void {
        if (s.fast) |*fh| fh.deinit();
        s.xs_buf.deinit();
        s.embed_quant_norm.deinit();
        if (s.q4_pipes) |qps| for (qps) |p| p.deinit();
        for (s.fuse_pipes) |p| p.deinit();
    }

    pub fn ownedBytes(s: *const State) u64 {
        return s.xs_buf.length();
    }

    fn fp(s: *const State, k: FuseKernel) mtl.Pipeline {
        return s.fuse_pipes[@backingInt(k)];
    }

    fn qp(s: *const State, k: Q4Kernel) mtl.Pipeline {
        return s.q4_pipes.?[@backingInt(k)];
    }

    /// Computes coalesced left-to-right Q4 group sums into `xs_buf` for `rows <= 64`.
    pub fn encodeQ4Xsum(s: *const State, e: mtl.ComputeEncoder, x: Ref, rows: u32, k: u32) void {
        const kg = k / plan.group_size;
        const stride = plan.xsStride(rows);
        e.setPipeline(s.qp(.xsum));
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(s.xs_buf, 0, 1);
        e.setValue(plan.Q4XsumArgs{ .rows = rows, .stride = stride, .k = k, .kg = kg }, 2);
        e.dispatchGroups(mtl.Size.of(rows, (kg + 63) / 64, 1), mtl.Size.of(64, 1, 1));
    }

    /// Dispatches a multi-row Q4 linear reading precomputed sums in `xs_buf`, returning true when taken.
    pub fn encodeQ4Linear(s: *const State, e: mtl.ComputeEncoder, mat: df2_q8.Q4Mat, x: Ref, y: Ref, rows: u32) bool {
        if (s.fast) |*fh| if (fh.encodeQ4Linear(e, .{ .w = mat.w, .sb = mat.sb, .n = mat.n, .k = mat.k, .sk = mat.sk }, x, s.xs_buf, y, rows)) return true;
        if (s.q4_pipes == null or rows == 0 or rows > plan.max_batch_rows) return false;
        const launch = plan.planLinearWith(mat.n, mat.sk, rows, s.q4_8kb) orelse return false;
        const pipe = switch (launch.kind) {
            .sk4_r16 => s.qp(.sk4_r16),
            .sk4_r32 => s.qp(.sk4_r32),
            .sk4_r64 => s.qp(.sk4_r64),
            .sk8_r16 => s.qp(.sk8_r16),
            .sk8_r32 => s.qp(.sk8_r32),
            .sk8_8kb_r16 => s.qp(.sk8_8kb_r16),
            .sk8_8kb_r32 => s.qp(.sk8_8kb_r32),
            .sk8_8kb_r64 => s.qp(.sk8_8kb_r64),
        };
        e.setPipeline(pipe);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(mat.w, 0, 1);
        e.setBuffer(mat.sb, 0, 2);
        e.setBuffer(s.xs_buf, 0, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(plan.Q4WideArgs{
            .rows = rows,
            .stride = plan.xsStride(rows),
            .n = mat.n,
            .k = mat.k,
            .kg = mat.k / plan.group_size,
        }, 5);
        e.dispatchGroups(mtl.Size.of(launch.grid_x, launch.grid_y, 1), mtl.Size.of(launch.threads, 1, 1));
        return true;
    }

    /// Dispatches the 4-SG zero-TG Q4 draft head reading precomputed sums in `xs_buf`.
    pub fn encodeQ4Head(s: *const State, e: mtl.ComputeEncoder, mat: df2_q8.Q4Mat, x: Ref, y: Ref, rows: u32) bool {
        if (s.fast) |*fh| if (fh.encodeQ4Head(e, .{ .w = mat.w, .sb = mat.sb, .n = mat.n, .k = mat.k, .sk = mat.sk }, x, s.xs_buf, y, rows)) return true;
        if (s.q4_pipes == null or rows == 0 or rows > plan.max_batch_rows) return false;
        const launch = plan.planHead(mat.n, rows) orelse return false;
        const pipe = switch (launch.kind) {
            .r16 => s.qp(.head_r16),
            .r32 => s.qp(.head_r32),
            .r64 => s.qp(.head_r64),
        };
        e.setPipeline(pipe);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(mat.w, 0, 1);
        e.setBuffer(mat.sb, 0, 2);
        e.setBuffer(s.xs_buf, 0, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(plan.Q4WideArgs{
            .rows = rows,
            .stride = plan.xsStride(rows),
            .n = mat.n,
            .k = mat.k,
            .kg = mat.k / plan.group_size,
        }, 5);
        e.dispatchGroups(mtl.Size.of(launch.grid_x, launch.grid_y, 1), mtl.Size.of(launch.threads, 1, 1));
        return true;
    }

    /// Batched multi-stream absorb: gather+xsum -> fc -> norm16+xsum -> ctx_kv -> single prep_ctx_batch.
    pub fn encodeAbsorbBatch(
        s: *const State,
        d: anytype,
        e: mtl.ComputeEncoder,
        segs: []const AbsorbItem(@TypeOf(d)),
    ) void {
        if (segs.len == 0) return;
        const c = &d.config;
        const h: u32 = c.hidden;
        const kvw: u32 = c.kv_heads * 128;
        const width_elems: u32 = @intCast(c.taps.len * c.hidden);
        var total_rows: u32 = 0;
        var a_segs: [plan.max_absorb_segs]plan.AbsorbSeg = undefined;
        var ctx_rows: [plan.max_batch_rows]plan.CtxRow = undefined;
        var kv_ptrs: [plan.max_absorb_segs * plan.max_layers * 2]u64 = undefined;
        var knorm_ptrs: [plan.max_layers]u64 = undefined;
        var src_ids: [plan.max_absorb_segs]mtl.objc.Id = undefined;
        var kv_ids: [plan.max_absorb_segs * plan.max_layers * 2 + plan.max_layers]mtl.objc.Id = undefined;
        var n_kv_ids: usize = 0;
        for (0..c.layers) |li| {
            const kn = d.w.layers[li].k_norm;
            knorm_ptrs[li] = kn.buffer.gpuAddress() + kn.offset;
            kv_ids[n_kv_ids] = kn.buffer.id;
            n_kv_ids += 1;
        }
        for (segs, 0..) |seg, si| {
            a_segs[si] = .{
                .src_ptr = seg.src.buf.gpuAddress() + seg.src.off,
                .row0 = total_rows,
                .rows = seg.rows,
                .pos0 = @intCast(seg.pos0),
                .seg_idx = @intCast(si),
            };
            src_ids[si] = seg.src.buf.id;
            for (0..seg.rows) |r| {
                ctx_rows[total_rows + r] = .{ .seg_idx = @intCast(si), .pos = @intCast(seg.pos0 + r) };
            }
            for (0..c.layers) |li| {
                const pi = (si * c.layers + li) * 2;
                kv_ptrs[pi] = seg.lane.k[li].gpuAddress();
                kv_ptrs[pi + 1] = seg.lane.v[li].gpuAddress();
                kv_ids[n_kv_ids] = seg.lane.k[li].id;
                kv_ids[n_kv_ids + 1] = seg.lane.v[li].id;
                n_kv_ids += 2;
            }
            total_rows += seg.rows;
        }
        const stride = plan.xsStride(total_rows);
        const fc_in: Ref = if (segs.len == 1) blk: {
            if (d.q8) |*q| if (q.q4Slot(df2_q8.Slot.fc) != null and s.q4_pipes != null) {
                s.encodeQ4Xsum(e, segs[0].src, total_rows, width_elems);
            };
            break :blk segs[0].src;
        } else blk: {
            const dst = Ref{ .buf = d.scratchBuf("gu"), .off = 0 };
            e.useResources(src_ids[0..segs.len], mtl.ResourceUsage.read);
            e.setPipeline(s.fp(.gather_taps_xsum));
            e.setBytes(std.mem.sliceAsBytes(a_segs[0..segs.len]), 0);
            e.setValue(plan.GatherXsumArgs{ .rows = total_rows, .width = width_elems, .xs_stride = stride, .n_segs = @intCast(segs.len) }, 1);
            e.setBuffer(dst.buf, dst.off, 2);
            e.setBuffer(s.xs_buf, 0, 3);
            e.dispatchGroups(mtl.Size.of(width_elems / plan.group_size, total_rows, 1), mtl.Size.of(64, 1, 1));
            break :blk dst;
        };
        const fcx = Ref{ .buf = d.scratchBuf("fcx"), .off = 0 };
        const hctx = Ref{ .buf = d.scratchBuf("hctx"), .off = 0 };
        const kv = Ref{ .buf = d.scratchBuf("kv"), .off = 0 };
        if (!s.projectSlotQ4(d, e, df2_q8.Slot.fc, fc_in, fcx, total_rows)) {
            d.projectSlotFallback(e, df2_q8.Slot.fc, d.w.fc, fc_in, fcx, total_rows);
        }
        e.setPipeline(s.fp(.norm16_xsum));
        e.setBuffer(fcx.buf, fcx.off, 0);
        e.setBuffer(d.w.hidden_norm.buffer, d.w.hidden_norm.offset, 1);
        e.setValue(plan.Norm16XsumArgs{ .rows = total_rows, .width = h, .eps = c.eps, .xs_stride = stride }, 2);
        e.setBuffer(hctx.buf, hctx.off, 3);
        e.setBuffer(s.xs_buf, 0, 4);
        e.dispatchGroups(mtl.Size.of(total_rows, 1, 1), mtl.Size.of(256, 1, 1));
        if (!s.projectSlotQ4(d, e, df2_q8.Slot.ctx_kv, hctx, kv, total_rows)) {
            d.projectSlotFallback(e, df2_q8.Slot.ctx_kv, d.w.ctx_kv, hctx, kv, total_rows);
        }
        e.useResources(kv_ids[0..c.layers], mtl.ResourceUsage.read);
        e.useResources(kv_ids[c.layers..n_kv_ids], mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.setPipeline(s.fp(.prep_ctx_batch));
        e.setBuffer(kv.buf, kv.off, 0);
        e.setBytes(std.mem.sliceAsBytes(knorm_ptrs[0..c.layers]), 1);
        e.setBytes(std.mem.sliceAsBytes(kv_ptrs[0 .. segs.len * c.layers * 2]), 2);
        e.setBytes(std.mem.sliceAsBytes(ctx_rows[0..total_rows]), 3);
        e.setValue(plan.PrepCtxBatchArgs{
            .rows = total_rows,
            .layers = c.layers,
            .kv_heads = c.kv_heads,
            .stride = c.layers * 2 * kvw,
            .ring = c.ring(),
            .eps = c.eps,
            .theta = c.theta,
        }, 4);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, total_rows, c.layers), mtl.Size.of(32, 1, 1));
        e.barrier();
    }

    fn projectSlotQ4(s: *const State, d: anytype, e: mtl.ComputeEncoder, slot: usize, x: Ref, y: Ref, rows: u32) bool {
        if (d.q8) |*q| if (q.q4Slot(slot)) |mat| return s.encodeQ4Linear(e, mat, x, y, rows);
        return false;
    }

    fn conv0Xsum(s: *const State, d: anytype, e: mtl.ComputeEncoder, conv: anytype, rows: u32) void {
        const c = &d.config;
        const x_ref = Ref{ .buf = d.scratchBuf("x"), .off = 0 };
        const dyn_ref = Ref{ .buf = d.scratchBuf("dyn"), .off = 0 };
        const xc_ref = Ref{ .buf = d.scratchBuf("xc"), .off = 0 };
        d.projectDense(e, conv.proj, x_ref, dyn_ref, rows);
        e.barrier();
        e.setPipeline(s.fp(.conv0_xsum));
        e.setBuffer(x_ref.buf, 0, 0);
        e.setBuffer(dyn_ref.buf, 0, 1);
        e.setBuffer(conv.base.buffer, conv.base.offset, 2);
        e.setValue(plan.Conv0XsumArgs{ .rows = rows, .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .xs_stride = plan.xsStride(rows) }, 3);
        e.setBuffer(xc_ref.buf, 0, 4);
        e.setBuffer(s.xs_buf, 0, 5);
        e.dispatchGroups(mtl.Size.of(c.hidden / plan.group_size, rows, 1), mtl.Size.of(64, 1, 1));
        e.barrier();
    }

    fn conv1Norm(s: *const State, d: anytype, e: mtl.ComputeEncoder, conv_base: ck.Tensor, norm_w: ck.Tensor, rows: u32) void {
        const c = &d.config;
        e.setPipeline(s.fp(.conv1_norm));
        e.setBuffer(d.scratchBuf("y"), 0, 0);
        e.setBuffer(d.scratchBuf("dyn"), 0, 1);
        e.setBuffer(conv_base.buffer, conv_base.offset, 2);
        e.setBuffer(d.scratchBuf("resid"), 0, 3);
        e.setBuffer(norm_w.buffer, norm_w.offset, 4);
        e.setValue(plan.Conv1NormArgs{ .rows = rows, .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .eps = c.eps }, 5);
        e.setBuffer(d.scratchBuf("x"), 0, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Fused DFlash2 block forward pass (5 layers + final norm + Q4 wide head + topk + batched walk).
    pub fn encodeBlocks(s: *const State, d: anytype, e: mtl.ComputeEncoder, blocks: anytype, slot_base: usize) void {
        const c = &d.config;
        const m = d.target;
        const n: usize = c.block;
        const rows: u32 = @intCast(blocks.len * n);
        const xs_stride = plan.xsStride(rows);
        const ids_off = df2_plan.idsPassByteOffset(slot_base, n);
        const L0 = &d.w.layers[0];
        if (m.embedQuant()) |q| {
            std.debug.assert(c.hidden <= 2304);
            e.setPipeline(s.embed_quant_norm);
            e.setBuffer(d.scratchBuf("ids"), ids_off, 0);
            e.setBuffer(m.weights.embed.buffer, m.weights.embed.offset, 1);
            e.setBuffer(q.aux0.buf, q.aux0.off, 2);
            e.setBuffer(q.aux1.buf, q.aux1.off, 3);
            e.setBuffer(m.weights.embed_norm.buffer, m.weights.embed_norm.offset, 4);
            e.setBuffer(L0.in_norm.buffer, L0.in_norm.offset, 5);
            e.setValue(EmbedQuantNormArgs{ .rows = rows, .width = c.hidden, .eps_emb = m.config.text.eps, .eps_norm = c.eps, .mode = q.mode, .halves = q.halves, .codebook = q.codebook, .global = q.global }, 6);
            e.setBuffer(d.scratchBuf("resid"), 0, 7);
            e.setBuffer(d.scratchBuf("x"), 0, 8);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        } else if (m.embedScale()) |sc| {
            e.setPipeline(s.fp(.embed_fp8_norm));
            e.setBuffer(d.scratchBuf("ids"), ids_off, 0);
            e.setBuffer(m.weights.embed.buffer, m.weights.embed.offset, 1);
            e.setBuffer(sc.ref.buf, sc.ref.off, 2);
            e.setBuffer(m.weights.embed_norm.buffer, m.weights.embed_norm.offset, 3);
            e.setBuffer(L0.in_norm.buffer, L0.in_norm.offset, 4);
            e.setValue(plan.EmbedFp8NormArgs{ .rows = rows, .width = c.hidden, .eps_emb = m.config.text.eps, .eps_norm = c.eps, .scale_stride = sc.stride, .scale_dtype = sc.dtype, .scale_row_div = sc.row_div }, 5);
            e.setBuffer(d.scratchBuf("resid"), 0, 6);
            e.setBuffer(d.scratchBuf("x"), 0, 7);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(s.fp(.embed_norm));
            e.setBuffer(d.scratchBuf("ids"), ids_off, 0);
            e.setBuffer(m.weights.embed.buffer, m.weights.embed.offset, 1);
            e.setBuffer(m.weights.embed_norm.buffer, m.weights.embed_norm.offset, 2);
            e.setBuffer(L0.in_norm.buffer, L0.in_norm.offset, 3);
            e.setValue(plan.EmbedNormArgs{ .rows = rows, .width = c.hidden, .eps_emb = m.config.text.eps, .eps_norm = c.eps }, 4);
            e.setBuffer(d.scratchBuf("resid"), 0, 5);
            e.setBuffer(d.scratchBuf("x"), 0, 6);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();
        for (0..c.layers) |i| {
            const L = &d.w.layers[i];
            if (i > 0) {
                s.conv1Norm(d, e, d.w.layers[i - 1].mlp_conv.base, L.in_norm, rows);
                e.barrier();
            }
            s.conv0Xsum(d, e, L.attn_conv, rows);
            if (!s.projectSlotQ4(d, e, df2_q8.Slot.layer(i, .qkv), .{ .buf = d.scratchBuf("xc") }, .{ .buf = d.scratchBuf("qkv") }, rows)) {
                d.projectSlotFallback(e, df2_q8.Slot.layer(i, .qkv), L.qkv, .{ .buf = d.scratchBuf("xc") }, .{ .buf = d.scratchBuf("qkv") }, rows);
            }
            e.barrier();
            if (s.fast) |*fh| {
                if (d.batch_attend and blocks.len > 1) {
                    fh.attendBatchFast(d, e, blocks, i, s.fp(.merge_vec_batch_xsum), s.xs_buf, xs_stride);
                } else for (blocks, 0..) |k, bi| {
                    fh.attendFast(d, e, k, i, bi * n, s.fp(.merge_vec_xsum), s.xs_buf, xs_stride);
                    if (bi + 1 < blocks.len) e.barrier();
                }
            } else if (d.batch_attend and blocks.len > 1) {
                d.attendBatchWithMerge(e, blocks, i, s.fp(.merge_vec_batch_xsum), s.xs_buf, xs_stride);
            } else for (blocks, 0..) |k, bi| {
                d.attendWithMerge(e, k, i, bi * n, s.fp(.merge_vec_xsum), s.xs_buf, xs_stride);
                if (bi + 1 < blocks.len) e.barrier();
            }
            e.barrier();
            if (!s.projectSlotQ4(d, e, df2_q8.Slot.layer(i, .o), .{ .buf = d.scratchBuf("attn") }, .{ .buf = d.scratchBuf("y") }, rows)) {
                d.projectSlotFallback(e, df2_q8.Slot.layer(i, .o), L.o, .{ .buf = d.scratchBuf("attn") }, .{ .buf = d.scratchBuf("y") }, rows);
            }
            e.barrier();
            s.conv1Norm(d, e, L.attn_conv.base, L.post_norm, rows);
            e.barrier();
            s.conv0Xsum(d, e, L.mlp_conv, rows);
            if (!s.projectSlotQ4(d, e, df2_q8.Slot.layer(i, .gu), .{ .buf = d.scratchBuf("xc") }, .{ .buf = d.scratchBuf("gu") }, rows)) {
                d.projectSlotFallback(e, df2_q8.Slot.layer(i, .gu), L.gu, .{ .buf = d.scratchBuf("xc") }, .{ .buf = d.scratchBuf("gu") }, rows);
            }
            e.barrier();
            e.setPipeline(s.fp(.silu_xsum));
            e.setBuffer(d.scratchBuf("gu"), 0, 0);
            e.setValue(plan.SiluXsumArgs{ .rows = rows, .width = c.ffn, .xs_stride = xs_stride }, 1);
            e.setBuffer(d.scratchBuf("act"), 0, 2);
            e.setBuffer(s.xs_buf, 0, 3);
            e.dispatchGroups(mtl.Size.of(c.ffn / plan.group_size, rows, 1), mtl.Size.of(64, 1, 1));
            e.barrier();
            if (!s.projectSlotQ4(d, e, df2_q8.Slot.layer(i, .down), .{ .buf = d.scratchBuf("act") }, .{ .buf = d.scratchBuf("y") }, rows)) {
                d.projectSlotFallback(e, df2_q8.Slot.layer(i, .down), L.down, .{ .buf = d.scratchBuf("act") }, .{ .buf = d.scratchBuf("y") }, rows);
            }
            e.barrier();
        }
        const last_base = d.w.layers[c.layers - 1].mlp_conv.base;
        var walk_slots: [8]plan.WalkSlot = undefined;
        var head_rows: u32 = rows;
        if (d.trim) {
            var src_rows: [plan.max_batch_rows]u32 = undefined;
            var out_r: u32 = 0;
            for (blocks, 0..) |k, bi| {
                walk_slots[bi] = .{ .row_base = out_r, .slots = k.depth, .seq_off = @intCast((slot_base + bi) * df2_plan.seq_slot_stride) };
                for (0..k.depth) |j| {
                    src_rows[out_r] = @intCast(bi * n + 1 + j);
                    out_r += 1;
                }
            }
            head_rows = out_r;
            e.setPipeline(s.fp(.conv1_norm_trim_xsum));
            e.setBuffer(d.scratchBuf("y"), 0, 0);
            e.setBuffer(d.scratchBuf("dyn"), 0, 1);
            e.setBuffer(last_base.buffer, last_base.offset, 2);
            e.setBuffer(d.scratchBuf("resid"), 0, 3);
            e.setBuffer(d.w.norm.buffer, d.w.norm.offset, 4);
            e.setBytes(std.mem.sliceAsBytes(src_rows[0..head_rows]), 5);
            e.setValue(plan.Conv1NormArgs{ .rows = head_rows, .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .eps = c.eps, .xs_stride = plan.xsStride(head_rows) }, 6);
            e.setBuffer(d.scratchBuf("x"), 0, 7);
            e.setBuffer(s.xs_buf, 0, 8);
            e.dispatchGroups(mtl.Size.of(head_rows, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            for (0..blocks.len) |bi| {
                walk_slots[bi] = .{ .row_base = @intCast(bi * n + 1), .slots = @intCast(n - 1), .seq_off = @intCast((slot_base + bi) * df2_plan.seq_slot_stride) };
            }
            e.setPipeline(s.fp(.conv1_norm_xsum));
            e.setBuffer(d.scratchBuf("y"), 0, 0);
            e.setBuffer(d.scratchBuf("dyn"), 0, 1);
            e.setBuffer(last_base.buffer, last_base.offset, 2);
            e.setBuffer(d.scratchBuf("resid"), 0, 3);
            e.setBuffer(d.w.norm.buffer, d.w.norm.offset, 4);
            e.setValue(plan.Conv1NormArgs{ .rows = rows, .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .eps = c.eps, .xs_stride = xs_stride }, 5);
            e.setBuffer(d.scratchBuf("x"), 0, 6);
            e.setBuffer(s.xs_buf, 0, 7);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();
        const x_ref = Ref{ .buf = d.scratchBuf("x") };
        const logits_ref = Ref{ .buf = d.scratchBuf("logits") };
        const head_stride: ?u32 = if (d.q8_head) |*qh| blk: {
            if (qh.q4Tensor()) |ht| {
                if (s.encodeQ4Head(e, ht, x_ref, logits_ref, head_rows)) break :blk ht.n;
            }
            break :blk null;
        } else null;
        // No barrier between Q4Head and hproj: both read x/xs_buf and write disjoint logits vs hid.
        const hproj_ok = s.projectSlotQ4(d, e, df2_q8.Slot.hproj, x_ref, .{ .buf = d.scratchBuf("hid") }, head_rows);
        d.finishHeadTopConcurrent(e, head_rows, head_stride, hproj_ok);
        var any_sampled = false;
        for (blocks) |k| if (k.sampling != null) {
            any_sampled = true;
            break;
        };
        if (any_sampled or d.w.cb_mode != 0) {
            var sample_slots: [8]plan.WalkSampleSlot = undefined;
            for (blocks, 0..) |k, bi| {
                const ws = walk_slots[bi];
                if (k.sampling) |samp| {
                    const rule = samp.gpuRule();
                    const halves = rule.seedHalves();
                    sample_slots[bi] = .{ .row_base = ws.row_base, .slots = ws.slots, .seq_off = ws.seq_off, .pos0 = @intCast(k.anchor + 1), .seed_lo = halves[0], .seed_hi = halves[1], .top_k = rule.top_k, .flags = 1, .inv_t = rule.inv_t, .top_p = rule.top_p, .min_log = rule.min_log, .alpha = d.gumbel_alpha };
                } else {
                    sample_slots[bi] = .{ .row_base = ws.row_base, .slots = ws.slots, .seq_off = ws.seq_off, .pos0 = @intCast(k.anchor + 1), .seed_lo = 0, .seed_hi = 0, .top_k = 0, .flags = 0, .inv_t = 1.0, .top_p = 1.0, .min_log = -std.math.inf(f32), .alpha = d.gumbel_alpha };
                }
            }
            if (d.w.cb_mode != 0) {
                d.encodeWalkQuantBatch(e, sample_slots[0..blocks.len]);
            } else {
                e.setPipeline(s.fp(.walk_batch_sample));
                e.setBuffer(d.scratchBuf("uv"), 0, 0);
                e.setBuffer(d.scratchBuf("ui"), 0, 1);
                e.setBuffer(d.scratchBuf("hid"), 0, 2);
                e.setBuffer(d.w.pred.buffer, d.w.pred.offset, 3);
                e.setBuffer(d.w.succ.buffer, d.w.succ.offset, 4);
                e.setBytes(std.mem.sliceAsBytes(sample_slots[0..blocks.len]), 5);
                e.setValue(plan.WalkBatchSampleArgs{ .n_blocks = @intCast(blocks.len), .rank = c.rank, .top = c.top, .vocab = d.vocab, .ustride = 32, .softcap = c.selector_softcap }, 6);
                e.setBuffer(d.scratchBuf("seq"), 0, 7);
                e.dispatchGroups(mtl.Size.of(blocks.len, 1, 1), mtl.Size.of(c.rank, 1, 1));
            }
        } else {
            e.setPipeline(s.fp(.walk_batch));
            e.setBuffer(d.scratchBuf("uv"), 0, 0);
            e.setBuffer(d.scratchBuf("ui"), 0, 1);
            e.setBuffer(d.scratchBuf("hid"), 0, 2);
            e.setBuffer(d.w.pred.buffer, d.w.pred.offset, 3);
            e.setBuffer(d.w.succ.buffer, d.w.succ.offset, 4);
            e.setBytes(std.mem.sliceAsBytes(walk_slots[0..blocks.len]), 5);
            e.setValue(plan.WalkBatchArgs{ .n_blocks = @intCast(blocks.len), .rank = c.rank, .top = c.top, .vocab = d.vocab, .ustride = 32 }, 6);
            e.setBuffer(d.scratchBuf("seq"), 0, 7);
            e.dispatchGroups(mtl.Size.of(blocks.len, 1, 1), mtl.Size.of(c.rank, 1, 1));
        }
        var any_tree = false;
        var edge_slots: [8]df2_tree.EdgesSlot = undefined;
        for (blocks, 0..) |k, bi| {
            if (k.tree) any_tree = true;
            edge_slots[bi] = .{ .row_base = walk_slots[bi].row_base, .slots = if (k.tree) walk_slots[bi].slots else 0, .seq_off = walk_slots[bi].seq_off };
        }
        if (any_tree) {
            e.barrier();
            d.encodeEdges(e, edge_slots[0..blocks.len], any_sampled);
        }
    }
};

pub fn AbsorbItem(comptime DrafterPtr: type) type {
    const Drafter = @typeInfo(DrafterPtr).pointer.child;
    return struct {
        lane: *const Drafter.LaneType,
        src: Ref,
        pos0: u64,
        rows: u32,
    };
}

comptime {
    if (@sizeOf(EmbedQuantNormArgs) != 32) @compileError("EmbedQuantNormArgs ABI drift");
}
