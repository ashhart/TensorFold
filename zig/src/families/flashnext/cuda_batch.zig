const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The batched pass: a chunk of rows through each layer at once, each row's bits those of a one-row pass.

        const std = @import("std");
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const gdn_fused = @import("cuda_gdn_fused.zig").NS(S);
        const marks = @import("cuda_batch_marks.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const load = @import("cuda_prompt_load.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const late = @import("cuda_batch_late.zig").NS(S);
        const hc = @import("cuda_batch_hc.zig").NS(S);
        const gdn_lanes = @import("cuda_batch_gdn_lanes.zig").NS(S);
        const ple_lanes = @import("cuda_batch_ple_lanes.zig").NS(S);
        const batch_lanes = @import("cuda_batch_lanes.zig").NS(S);
        const tiles = @import("cuda_tiles.zig").NS(S);
        const tk = @import("cuda_tile_kernels.zig");
        const moe_native = @import("cuda_moe_native.zig").NS(S);
        const round_prof = @import("cuda_round_prof.zig").NS(S);
        const ops = @import("cuda_batch_ops.zig").NS(S);
        const split_lane = @import("cuda_split_lane.zig").NS(S);
        const gdn_launch = @import("cuda_batch_gdn_launch.zig").NS(S);
        const loop_pass = @import("cuda_loop_pass.zig").NS(S);

        const layers_n = wt.layers_n;
        const linear_n = wt.linear_n;
        const dims = wt.dims;
        const streams = wt.streams;
        const wide = wt.wide;
        const low = wt.low;
        const eps = wt.eps;
        const vocab = wt.vocab;
        const experts_n = wt.experts_n;
        const moe_w = wt.moe_w;
        const tile = wt.tile;
        const head_dim = wt.head_dim;
        const index_heads = wt.index_heads;
        const index_dim = wt.index_dim;
        const half = wt.half;
        const proj_n = wt.proj_n;
        const nch = wt.nch;
        const ple_layer = wt.ple_layer;
        const ple_tail_n = wt.ple_tail_n;
        const hc_sk = wt.hc_sk;
        const out_sk = wt.out_sk;
        const Q4 = wt.Q4;
        const HcW = wt.HcW;
        const Layer = load.Layer;
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        /// Normed-stream partial sums a row: D / 256 blocks of each stream.
        pub const pss_n = (dims / 256) * streams;
        /// Attention rows a _chunks launch takes (its scratch: rows x nch x heads x dim fp32).
        pub const att_rows = parts.att_rows;
        /// Rows a pass holds at most unless asked for more.
        pub const default_chunk = parts.default_chunk;
        pub const max_chunk = parts.max_chunk;
        const ratio = wt.index_ratio;
        const top = wt.index_top;
        const idw = wt.index_idw;
        const cubin_qmm: [:0]const u8 = "_ZN6tf_qmm10qmm_kernelILi32ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
        /// Pairs an expert item takes: the core rows kernel's tile.
        const rows_tile: usize = cuda.experts.RowsExperts.tile;
        const plan_small: usize = cuda.grouped.small;

        pub const cint = wt.cint;

        fn cdiv(a: usize, b: usize) usize {
            return (a + b - 1) / b;
        }
        pub const Logits = parts.Logits;
        pub const HcKeep = parts.HcKeep;
        pub const LayerKeep = parts.LayerKeep;
        pub const Keep = parts.Keep;
        pub const Span = parts.Span;
        pub const MoeAdd = parts.MoeAdd;
        pub const pocket_stride = parts.pocket_stride;
        pub const max_taps = @import("cuda_dflash2_config.zig").max_taps;
        pub const Taps = parts.Taps;
        pub const Hooks = parts.Hooks;
        pub const Mark = parts.Mark;
        pub const max_marks = parts.max_marks;
        pub const late_rows = parts.late_rows;
        pub const late_store = parts.late_store;
        pub const late_row_bytes = parts.late_row_bytes;
        pub const Kernels = parts.Kernels;
        const Gdn = @import("cuda_batch_kernels.zig").NS(S).Gdn;
        pub const Scratch = parts.Scratch;
        pub const SeqState = parts.SeqState;
        pub const scoreStride = parts.scoreStride;
        pub const scoreBytes = parts.scoreBytes;
        pub const Lane = parts.Lane;
        pub const Model = parts.Model;
        const Gather = parts.Gather;

        pub fn Pass(comptime Tri: type) type {
            return struct {
                const Self = @This();

                gpa: std.mem.Allocator,
                io: std.Io,
                stream: cuda.Stream,
                tri: Tri,
                k: *const Kernels,
                s: *Scratch,
                m: Model,
                seq: SeqState,
                hooks: Hooks,
                reuse: ?@import("cuda_qsa_reuse.zig").Call = null,
                /// A decode round: row r is lanes[r]'s token at its own position and state.
                lanes: []const Lane = &.{},
                rows: usize = 0,
                pos0: usize = 0,
                /// The MoE write-back the next layer (or the head) applies first, and the layer it came from.
                pending: ?usize = null,
                /// K slices the last out projection wrote to part (1 when the prompt tile folded them).
                out_slices: usize = out_sk,
                prepared: bool = false,
                /// The pending write-back's branch sits in fp32 in moe_f32 (something added to it, or it is kept).
                pending_f32: bool = false,
                /// stageWindow queued the pass's uploads (ids, positions, n-gram rows): it launches kernels.
                staged: bool = false,
                /// This round's lanes take their attention in one launch a kernel (batch_lanes).
                lanes_attn: bool = false,
                /// A lone prompt pass's rows gathered a pass ahead; null: each pass gathers its own.
                ahead: ?*@import("cuda_ple_next.zig").NS(S).Next = null,
                gdn_lanes_staged: bool = false,
                gdn_lanes_widest: usize = 0,
                gdn_lanes_keeps: u64 = 0,
                ple_lanes_staged: bool = false,
                ple_lanes_widest: usize = 0,
                tap_lanes_staged: bool = false,
                tap_lanes_widest: usize = 0,
                /// The engine's part profiler (TF_FLASHNEXT_ROUND_PROFILE): null unless the switch is on.
                prof: ?*round_prof.Prof = null,
                /// Looped overlay LoRAs for this step (cuda_loop_pass.zig); null uses stock blocks.
                lora: ?@import("cuda_loop_state.zig").At = null,

                // ---- launches ----

                /// qmm.cu's arithmetic over m rows into out (bf16) or part (fp32 K slices); the slices.
                pub fn lane(self: *Self, x: u64, xs: u64, w: Q4, out: u64, part: u64, m: usize, sk: usize) !usize {
                    if (w.tail != null) return @import("cuda_batch_tail.zig").lane(self, x, xs, w, out, part, m, sk);
                    return if (w.isSplitParts()) hc.laneParts(self, x, w, out, m, sk) else tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk, tiles.reducedOk(self.tri));
                }
                pub fn sumSlices(self: *Self, part: u64, out: u64, bf16: bool, n: usize, sk: usize) !void {
                    return ops.sumSlices(self.k, self.stream, part, out, bf16, n, sk);
                }
                pub fn shiftWindow(self: *Self, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
                    return ops.shiftWindow(self.k, self.stream, win, rows_ptr, stride, n, taps, c);
                }
                /// rows x width 16-bit columns from src (src_pitch values a row) to dst (dst_pitch); dst 0: none.
                pub fn copyCols(self: *Self, src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, rows: usize) !void {
                    return ops.copyCols(self.k, self.stream, src, src_pitch, dst, dst_pitch, width, rows);
                }
                /// The adds to layer `l`'s MoE output: a training pass's, else the model's pockets; null: none there.
                pub fn addAt(self: *const Self, l: usize) ?MoeAdd {
                    const m = self.hooks.moe_add orelse self.m.pocket orelse return null;
                    return if (m.at(l)) m else null;
                }

                pub fn copy(self: *Self, dst: u64, src: u64, n: usize) !void {
                    if (dst == 0 or n == 0) return;
                    const d = self.stream.d;
                    try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, self.stream.handle), "cuMemcpyDtoDAsync");
                }

                /// A queued copy from pinned host bytes (the scratch's staging), unchanged until it lands.
                pub fn upload(self: *Self, dst: u64, bytes: []const u8) !void {
                    try self.s.upload(dst, bytes);
                }

                // ---- the blocks ----

                /// The pending MoE output (or none: mode 0, the streams' sums) into rows [r0, r0 + n).
                pub fn writeback(self: *Self, r0: usize, n: usize) !void {
                    const s = self.s;
                    const dummy = s.dummy;
                    const h = s.h + r0 * wide * 2;
                    const pss = s.pss + r0 * pss_n * 4;
                    const inj = s.inj + r0 * streams * 2;
                    const rs = self.rows * dims;
                    if (self.pending == null) {
                        try self.tri.hcWriteback(h, h, pss, dummy, "*bf16", dummy, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 0, 1, 1, 1);
                        return;
                    }
                    self.pending = null;
                    if (self.pending_f32) {
                        // the fp32 branch rounded once, as MODE 2 rounds its sum (a slice of one)
                        self.pending_f32 = false;
                        try self.tri.hcWriteback(h, h, pss, s.moe_f32 + r0 * dims * 4, "*fp32", inj, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 4, 1, 1, 1);
                        return;
                    }
                    const y = s.y + r0 * s.slots * dims * 4;
                    const wts = s.wts + r0 * s.slots * 4;
                    try self.tri.hcWriteback(h, h, pss, dummy, "*bf16", inj, y, "*fp32", wts, "*fp32", rs, n, dims, streams, 2, s.slots - 1, s.slots, 1);
                }

                /// A read-out over rows [r0, r0 + n) of the streams: mixed and its group sums, and the inject gates.
                pub fn readout(self: *Self, hc_w: HcW, r0: usize, n: usize) !void {
                    return self.readoutKeep(hc_w, r0, n, .{});
                }

                /// readout, keeping what its backward reads (rows r0 = 0 on): streams, normed rows, v, up.
                pub fn readoutKeep(self: *Self, hc_w: HcW, r0: usize, n: usize, keep: HcKeep) !void {
                    const s = self.s;
                    const h = s.h + r0 * wide * 2;
                    const pss = s.pss + r0 * pss_n * 4;
                    const inj = s.inj + r0 * streams * 2;
                    const norm = s.norm + r0 * wide * 2;
                    const act = s.act + r0 * low * 2;
                    const xs_act = s.xs_act + r0 * (low / 32) * 4;
                    if (hc_w.down.isNative()) {
                        if (std.meta.eql(keep, HcKeep{}) and hc.promptFused(self, hc_w, n)) return tiles.readoutFused(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
                        try self.tri.hcNormalize(h, pss, hc_w.scale.ptr, norm, eps, n, dims, streams);
                        return hc.readoutNative(self, hc_w, r0, n);
                    }
                    if (n >= self.k.forms.readout_rows and self.tri.readoutTilesOwned() and std.meta.eql(keep, HcKeep{})) return tiles.readout(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
                    try self.copy(keep.h, h, n * wide * 2);
                    if (hc_sk * n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor;
                    try self.tri.hcDown(h, pss, hc_w.scale.ptr, norm, hc_w.down.w.ptr, hc_w.down.s.ptr, hc_w.down.b.ptr, s.dn, s.hc_part, eps, n, hc_w.n_down, wide, dims, dims / 256, streams, hc_sk);
                    if (keep.v != 0) try self.sumSlices(s.hc_part, keep.v, false, n * hc_w.n_down, hc_sk);
                    const inj_ptr = if (hc_w.has_inj == 1) inj else act;
                    try self.tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, hc_sk, n, streams, low, hc_w.n_down, hc_w.has_inj);
                    const mixed = s.mixed + r0 * dims * 2;
                    const xsm = s.xsm + r0 * (dims / 32) * 4;
                    if (keep.up != 0) {
                        try self.tri.hcUpmixUp(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, keep.up, n, wide, low, dims, streams);
                    } else try self.tri.hcUpmix(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, n, wide, low, dims, streams);
                    try self.copy(keep.normed, norm, n * wide * 2);
                    if (hc_w.has_inj == 1) try self.copy(keep.inject, inj, n * streams * 2);
                }

                pub fn pleBlock(self: *Self, lw: *const Layer, ids: []const u32) !void {
                    const s = self.s;
                    const n = self.rows;
                    // the rows' n-gram embeddings (host gathers from the mapped table) are already uploaded by `stage`
                    _ = ids;
                    _ = try self.lane(s.ple_emb, s.ple_xs, lw.key, s.ple_keys, s.dummy, n, 1);
                    const vsk = try self.lane(s.ple_emb, s.ple_xs, lw.val, s.dummy, s.ple_part, n, 4);
                    try self.sumSlices(s.ple_part, s.ple_vals, true, n * dims, vsk);
                    try self.tri.pleGate(s.ple_keys, s.ple_vals, s.h, lw.nk.ptr, lw.nq.ptr, s.ple_gated, s.ple_pss, eps, n, dims, streams);
                    if (self.lanes.len == 0) {
                        try self.tri.pleConv(s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow, eps, n, dims, streams, 4, 3);
                        try marks.tails(self);
                        try self.shiftWindow(self.seq.tail.ptr, s.ple_nrow, wide, n, ple_tail_n, wide);
                        return;
                    }
                    // shared rounds: each lane's rows convolved over its own stream's tail
                    if (try ple_lanes.once(self, lw)) return;
                    var row0: usize = 0;
                    for (self.lanes) |l| {
                        const g = row0 * wide * 2;
                        try self.tri.pleConv(s.ple_gated + g, s.ple_pss + row0 * streams * 4, lw.nc.ptr, l.seq.tail.ptr, lw.ple_cw.ptr, s.h + g, s.h + g, s.ple_nrow + g, eps, l.rows, dims, streams, 4, 3);
                        try self.shiftWindow(l.seq.tail.ptr, s.ple_nrow + g, wide, l.rows, ple_tail_n, wide);
                        row0 += l.rows;
                    }
                }

                pub fn gdnBlock(self: *Self, lw: *const Layer, layer: usize, li: usize, keep: LayerKeep) !void {
                    const s = self.s;
                    const n = self.rows;
                    const h = lw.heads;
                    const g = try self.k.gdnSet(h); // before any launch: the full kernels, or the _h8 twins for a rank's half
                    const pw = h.projWidth();
                    const cd = h.convDim();
                    _ = try self.lane(s.mixed, s.xsm, lw.proj, s.proj, s.dummy, n, 1);
                    if (self.lora) |at| try loop_pass.gdnProj(self, at, pw);
                    // a lone pass keeps its projection and conv window (logged windows fold them into front_log)
                    if (self.lanes.len == 0 and keep.log == 0) {
                        try self.copy(keep.proj, s.proj, n * pw * 2);
                        try self.copy(keep.hist, self.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
                    }
                    // every row's conv, norms and gates, the recurrence, then the gated norm
                    const vsplit = self.lanes.len == 0 and n >= 64 and keep.log == 0 and h.eql(.full) and self.k.gdn_vsplit != null;
                    const fused = !vsplit and self.lanes.len == 0 and (n >= 64 or marks.inPass(self)) and self.k.forms.gdn_fused;
                    const fast_gdn = !vsplit and !fused and self.lanes.len == 0 and n >= 64 and !marks.inPass(self) and keep.log == 0 and h.nv == gdn.nv and self.k.gdn_prompt != null;
                    const cuts = try marks.cuts(self, li, fused or vsplit);
                    if (fused and keep.log != 0) return error.UnexpectedTensor;
                    if (fused) {
                        // the three in one kernel a value head: the same per-row op sequences
                        const st = self.seq.state[li].ptr;
                        const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = if (keep.state_out != 0) keep.state_out else st, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
                        try gdn_fused.launch(g.fused, self.k.pdl, self.stream, in, n, s.gout, s.gxs);
                    } else if (vsplit) {
                        try gdn_launch.front(self, g, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, s.gk, s.gv, s.ggb);
                        try gdn_launch.vsplit(self, s.gq, s.gk, s.gv, s.ggb, self.seq.state[li].ptr, keep.state_out, n, s.ys, cuts);
                    } else if (fast_gdn) {
                        try gdn_launch.rowsPrompt(self, g, lw, li, keep.state_out, n);
                    } else if (self.lanes.len == 0 and keep.log != 0) {
                        // pending rows (one GPU, whole heads: --tp refuses them): the window into the log
                        try late.front(self.k, self.stream, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, keep);
                        try late.chain(self.k, self.stream, s.gq, keep, self.seq.state[li].ptr, n, s.ys);
                    } else if (self.lanes.len == 0) {
                        try gdn_launch.front(self, g, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, s.gk, s.gv, s.ggb);
                        try gdn_launch.chain(self, g, h, s.gq, s.gk, s.gv, s.ggb, self.seq.state[li].ptr, keep.state_out, n, s.ys);
                    } else if (!try gdn_lanes.once(self, lw, layer, li)) {
                        // shared rounds: each lane's rows kept, fronted and chained on its own conv window and state
                        var row0: usize = 0;
                        for (self.lanes) |l| {
                            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
                            const proj = s.proj + row0 * pw * 2;
                            const qk = row0 * h.nk * gdn.dk * 4;
                            const v = row0 * h.valueDim() * 4;
                            const gb = row0 * h.nv * 2 * 4;
                            if (lk.log != 0) {
                                try late.front(self.k, self.stream, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, lk);
                                try late.chain(self.k, self.stream, s.gq + qk, lk, l.seq.state[li].ptr, l.rows, s.ys + v);
                            } else {
                                try self.copy(lk.proj, proj, l.rows * pw * 2);
                                try self.copy(lk.hist, l.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
                                try gdn_launch.front(self, g, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb);
                                try gdn_launch.chain(self, g, h, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb, l.seq.state[li].ptr, lk.state_out, l.rows, s.ys + v);
                            }
                            // the lane's conv window moves on now: the gated norm below reads none of it
                            try self.shiftWindow(l.seq.conv[li].ptr, proj, pw, l.rows, gdn.taps - 1, cd);
                            row0 += l.rows;
                        }
                    }
                    if (!fused) try gdn_fused.norm(g.norm, self.k.pdl, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, s.gxs, n, h);
                    if (self.lanes.len == 0) try self.shiftWindow(self.seq.conv[li].ptr, s.proj, pw, n, gdn.taps - 1, cd);
                    self.out_slices = try split_lane.out(self, s.gout, s.gxs, lw);
                    if (self.lora) |at| try loop_pass.outProj(self, at, s.gout, true);
                }

                pub fn attnBlock(self: *Self, lw: *const Layer, ai: usize) !void {
                    return self.attnBlockKeep(lw, ai, .{});
                }

                /// Projection, rope and only the KV/indexer cache writes for a prompt whose outputs are unread.
                pub fn attnBlockCache(self: *Self, lw: *const Layer, ai: usize) !void {
                    return @import("cuda_batch_cache.zig").NS(S).block(self, lw, ai);
                }

                /// attnBlock, keeping its q|gate, k and v projections and o_proj's input.
                pub fn attnBlockKeep(self: *Self, lw: *const Layer, ai: usize, keep: LayerKeep) !void {
                    const s = self.s;
                    const n = self.rows;
                    const pa = s.proj;
                    const h = lw.heads;
                    const pn = h.projN();
                    _ = try self.lane(s.mixed, s.xsm, lw.proj, pa, s.dummy, n, 1);
                    if (self.lora) |at| try loop_pass.attnProj(self, at, pn);
                    const qw2 = h.q * 2 * head_dim;
                    const kw = h.kv * head_dim;
                    try self.copyCols(pa, pn, keep.pq, qw2, qw2, n);
                    try self.copyCols(pa + qw2 * 2, pn, keep.pk, kw, kw, n);
                    try self.copyCols(pa + (qw2 + kw) * 2, pn, keep.pv, kw, kw, n);
                    if (self.lanes_attn) {
                        try batch_lanes.attn(self, lw, ai, pa);
                    } else if (self.lanes.len > 0) {
                        // shared rounds: each lane's rope, cache writes, selection and attention
                        const own_seq = self.seq;
                        const own_pos0 = self.pos0;
                        defer {
                            self.seq = own_seq;
                            self.pos0 = own_pos0;
                        }
                        var row0: usize = 0;
                        for (self.lanes, 0..) |l, i| {
                            self.seq = l.seq;
                            self.pos0 = l.pos;
                            try self.attnRows(lw, ai, pa + row0 * pn * 2, l.rows, .{ .pos = s.pos + i * 16, .q = s.q + row0 * h.q * head_dim * 2, .iq = s.iq + row0 * index_heads * index_dim * 2, .ao = s.ao + row0 * h.q * head_dim * 2 });
                            row0 += l.rows;
                        }
                    } else try self.attnRows(lw, ai, pa, n, .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao });
                    const gated = if (keep.gated != 0) keep.gated else s.gated;
                    try self.tri.attnGate(s.ao, pa, gated, s.gxs_attn, n, pn, h.q, head_dim);
                    self.out_slices = try split_lane.out(self, gated, s.gxs_attn, lw);
                    if (self.lora) |at| try loop_pass.outProj(self, at, gated, false);
                }

                /// Where attnRows reads its rows' positions (16 bytes apart) and writes queries and outputs.
                pub const RowsAt = @import("cuda_batch_cache.zig").NS(S).RowsAt;

                /// `n` rows of rope, KV/indexer cache writes and pooling, without proposal scores or attention outputs.
                pub fn attnRowsCache(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void {
                    return @import("cuda_batch_cache.zig").NS(S).rows(self, lw, ai, pa, n, at);
                }
                /// `n` rows of attention and all of its proposal outputs; the default full path.
                pub fn attnRows(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void {
                    try self.attnRowsCache(lw, ai, pa, n, at);
                    const s = self.s;
                    const h = lw.heads;
                    const qr = h.q * head_dim * 2; // a row's queries, and its attention output
                    const kc = self.seq.kc[ai].ptr;
                    const vc = self.seq.vc[ai].ptr;
                    const pooled = self.seq.pooled[ai].ptr;
                    const pg = self.seq.pg;
                    const nb = scoreStride(self.seq.cap);
                    // prompt rows: selections for up to fused_rows rows, then one fused launch
                    const fused = n > att_rows and self.tri.fusedAttentionOwned();
                    const group: usize = if (fused) parts.fused_rows else att_rows;
                    var g0: usize = 0;
                    while (g0 < n) : (g0 += group) {
                        const gm = @min(group, n - g0);
                        var r0 = g0;
                        while (r0 < g0 + gm) : (r0 += att_rows) {
                            const m = @min(att_rows, g0 + gm - r0);
                            const ends = self.pos0 + r0 + m;
                            if (ends > self.seq.cap) return error.UnexpectedTensor;
                            const pos = at.pos + (r0 / att_rows) * 16;
                            const iq = at.iq + r0 * index_heads * index_dim * 2;
                            const sel = r0 - g0; // this block's rows in the selection buffers
                            // rows past `top` complete blocks score theirs; _scores leaves the rest
                            const reuse = @import("cuda_qsa_reuse.zig").NS(S);
                            const candidate: ?@import("cuda_qsa_reuse.zig").Call = if (comptime reuse.supported) self.reuse else null;
                            if (candidate) |call| {
                                std.debug.assert(n == 1 and ai == 0 and self.lanes.len == 0);
                                try reuse.run(self, call, iq, pooled, pos, nb, ends);
                            } else {
                                if (ends / ratio > top) try self.tri.qsaScores(iq, pooled, pos, self.seq.scores, nb, m, @min(nb, cdiv(ends, ratio)), pg);
                                try @import("cuda_qsa_select.zig").NS(S).run(self, m, ends, pos, s.qids + sel * idw * 4, s.qnk + sel * 4, s.qspr + sel * 4, nb);
                            }
                            if (!fused) {
                                const chunks = cdiv(@min(ends, wt.dense_keys), 512);
                                try self.tri.attnChunks(at.q + r0 * qr, kc, vc, pos, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, m, h, chunks, true, pg);
                                try self.tri.attnMerge(s.po, s.pm, s.pl, pos, at.ao + r0 * qr, s.qnk, s.qspr, m, h, true);
                            }
                        }
                        if (fused) try self.tri.attnFused(at.q + g0 * qr, kc, vc, at.pos + (g0 / att_rows) * 16, at.ao + g0 * qr, s.qids, s.qnk, s.qspr, gm, h, pg);
                    }
                }

                /// Router, each row's ten experts and the shared one, the grouped expert launches: y fp32.
                pub fn moeBlock(self: *Self, lw: *const Layer) !void {
                    return self.moeBlockKeep(lw, .{});
                }

                /// moeBlock, keeping its input, experts and weights.
                pub fn moeBlockKeep(self: *Self, lw: *const Layer, keep: LayerKeep) !void {
                    const s = self.s;
                    const n = self.rows;
                    const pairs = n * s.slots;
                    try self.copy(keep.moe_x, s.mixed, n * dims * 2);
                    const pre_side = if (lw.native_experts) |*native| try moe_native.markShared(self, native, n) else null;
                    try self.tri.routerMany(s.mixed, lw.router.ptr, s.router_l, dims, n);
                    var side_live = if (pre_side) |x| try moe_native.launchShared(self, x, &lw.native_experts.?, n) else null;
                    errdefer if (side_live) |x| moe_native.abortShared(self, x);
                    if (self.lora) |at| try loop_pass.router(self, at);
                    try self.tri.topkMany(s.router_l, s.picks, s.wts, n, s.slots);
                    try self.copy(keep.moe_ids, s.picks, pairs * 4);
                    try self.copy(keep.moe_wts, s.wts, pairs * 4);
                    const e = experts_n + 1;
                    const plan: cuda.grouped.Plan = .{ .members = s.members, .items = s.items, .counts = s.counts, .rank = s.rank, .hist = s.hist };
                    if (lw.native_experts) |*native| return moe_native.run(self, native, n, pairs, plan, moe_native.takeSide(&side_live));
                    if (n >= 64) {
                        if (self.k.tiles.fexp_up.handle == null) return error.UnsupportedQuantization;
                        // prompt rows on 64-pair factored tiles, expert_rows' bits
                        try self.k.router.route(self.stream, s.picks, pairs, e, tk.fexp_tile, plan);
                        const items64 = cdiv(pairs, tk.fexp_tile) + e;
                        try tiles.expertsMaybeIdx(self.stream, self.k.tiles.fexp_up, self.k.tiles.fexp_idx_up, 2, s.mixed, dims, s.slots, lw.experts_up.ptr, lw.experts_up_table.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items64);
                        try tiles.expertsMaybeIdx(self.stream, self.k.tiles.fexp_down, self.k.tiles.fexp_idx_down, 4, s.moe_act, moe_w, 0, lw.experts_down.ptr, lw.experts_down_table.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items64);
                        return;
                    }
                    if (self.k.moe.up_fn.handle == null) return error.UnsupportedQuantization;
                    try self.k.router.route(self.stream, s.picks, pairs, e, rows_tile, plan);
                    const items = cdiv(pairs, rows_tile) + e;
                    try self.k.moe.runMaybeIdx(self.stream, true, s.mixed, dims, s.slots, lw.experts_up.ptr, lw.experts_up_table.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items);
                    try self.k.moe.runMaybeIdx(self.stream, false, s.moe_act, moe_w, 0, lw.experts_down.ptr, lw.experts_down_table.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items);
                }

                // ---- the pass ----

                /// Token ids and positions onto the device from the scratch's pinned copies.
                pub fn stage(self: *Self, ids: []const u32) !void {
                    const s = self.s;
                    const n = ids.len;
                    if (!self.prepared) try s.ready();
                    for (ids) |v| if (v >= vocab) return error.InvalidToken; // embed reads the table at id unchecked
                    const id32 = s.hostIds(n);
                    for (id32, ids) |*o, v| o.* = @intCast(v);
                    try self.upload(s.ids, std.mem.sliceAsBytes(id32));
                    const blocks = if (self.lanes.len > 0) self.lanes.len else cdiv(n, att_rows);
                    // one int a block (a round: a row), 16 bytes apart: _chunks and _merge take POS0 16-byte aligned
                    const pos = s.hostPos(blocks * 4);
                    @memset(pos, 0);
                    for (0..blocks) |b| pos[4 * b] = @intCast(if (self.lanes.len > 0) self.lanes[b].pos else self.pos0 + b * att_rows);
                    try self.upload(s.pos, std.mem.sliceAsBytes(pos));
                    self.lanes_attn = batch_lanes.useAttn(self, n);
                    if (self.lanes_attn) try batch_lanes.stageAttn(self);
                    self.gdn_lanes_staged = try gdn_lanes.stage(self);
                    self.ple_lanes_staged = try ple_lanes.stage(self);
                    self.tap_lanes_staged = try ple_lanes.stageTaps(self);
                    if (!self.prepared) try s.uploaded();
                }

                /// One chunk of rows at positions pos0.. through every layer and the head.
                pub fn chunk(self: *Self, ids: []const u32, pos0: usize, logits_host: ?[]u8) !void {
                    const s = self.s;
                    const n = ids.len;
                    const t0 = std.Io.Clock.awake.now(self.io).toNanoseconds();
                    const prof = self.prof;
                    defer if (Kernels.profile() or prof != null) {
                        self.complete() catch {};
                        const wall = @as(f64, @floatFromInt(std.Io.Clock.awake.now(self.io).toNanoseconds() - t0)) / 1e6;
                        if (Kernels.profile()) std.debug.print("batch: {d} rows at {d} in {d:.1} ms\n", .{ n, pos0, wall });
                        if (prof) |p| p.finish(.head, n, wall);
                    };
                    if (n == 0 or n > s.cap) return error.UnexpectedTensor;
                    if (self.lanes.len > 0) {
                        // shared rounds read every row's scores; a lane keeps its own rollback and hidden rows
                        if (self.hooks.logits != .all or self.hooks.keep != null or self.hooks.streams != 0 or self.hooks.moe_add != null) return error.UnexpectedTensor;
                        try batch_lanes.checkLanes(self.lanes, n);
                    } else if (pos0 + n > self.seq.cap) return error.UnexpectedTensor;
                    self.rows = n;
                    self.pos0 = pos0;
                    self.pending = null;
                    self.pending_f32 = false;
                    if (prof) |p| p.begin();
                    // the gather writes the scratch's pinned rows, so the last pass's uploads must have read them first
                    if (!self.prepared and !self.staged) try s.ready();
                    const emb = s.hostEmb(n);
                    const xs = s.hostXs(n);
                    var gather: Gather = .{ .ngram = self.m.ngram, .history = self.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = self.io, .lanes = self.lanes };
                    const own = !self.prepared and !self.staged and self.lanes.len == 0 and self.m.loop == null;
                    const ahead = if (self.ahead) |a| own and a.covers(self.seq.history[0..], ids) else false;
                    var thread: ?std.Thread = if (self.prepared or self.staged or ahead) null else try std.Thread.spawn(.{}, Gather.main, .{&gather});
                    defer if (thread) |th| th.join();
                    if (!self.staged) try self.stage(ids);
                    try @import("cuda_batch_input.zig").NS(S).embed(self, n);
                    if (prof) |p| p.mark(.input);
                    if (self.m.loop) |lp| try loop_pass.layers(self, lp, ids, &gather, &thread) else for (self.m.layers, 0..) |*lw, layer| {
                        const keep: LayerKeep = if (self.hooks.keep) |kp| kp.layers[layer] else .{};
                        if (layer == ple_layer) {
                            if (thread) |th| th.join();
                            thread = null;
                            if (ahead) try self.ahead.?.take(self.m.ngram, self.seq.history[0..], ids, emb, xs);
                            if (gather.failed) |err| return err;
                            if (Kernels.profile()) std.debug.print("batch: {d} rows' n-gram rows gathered on the host in {d:.1} ms\n", .{ n, @as(f64, @floatFromInt(gather.ns)) / 1e6 });
                            try @import("cuda_batch_input.zig").NS(S).uploadNgrams(self, emb, xs);
                            if (self.ahead) |a| if (own) a.start(self.gpa, self.m.ngram, self.seq.history[0..], self.hooks.next);
                            if (self.pending != null) try self.writeback(0, n);
                            try self.pleBlock(lw, ids);
                            if (prof) |p| p.mark(.input);
                        }
                        if (hc.fuses(self, lw.attn_hc, n, keep.attn_hc)) {
                            try hc.writebackNorm(self, lw.attn_hc, 0, n);
                            try hc.readoutNative(self, lw.attn_hc, 0, n);
                        } else {
                            try self.writeback(0, n);
                            try self.readoutKeep(lw.attn_hc, 0, n, keep.attn_hc);
                        }
                        if (self.hooks.taps.count > 0) {
                            const tc: usize = self.hooks.taps.count;
                            const pitch = tc * dims;
                            for (0..tc) |ti| {
                                if (self.hooks.taps.layers[ti] == layer) {
                                    if (self.lanes.len > 0) {
                                        if (!try ple_lanes.copyTaps(self, ti, pitch)) {
                                            var row0: usize = 0;
                                            for (self.lanes) |l| {
                                                if (l.taps != 0) try self.copyCols(s.mixed + row0 * dims * 2, dims, l.taps + ti * dims * 2, pitch, dims, l.rows);
                                                row0 += l.rows;
                                            }
                                        }
                                    } else if (self.hooks.taps.dst != 0) {
                                        try self.copyCols(s.mixed, dims, self.hooks.taps.dst + ti * dims * 2, pitch, dims, n);
                                    }
                                }
                            }
                        }
                        if (lw.linear) try self.gdnBlock(lw, layer, wt.linearIndex(layer), keep) else try self.attnBlockKeep(lw, wt.attnIndex(layer), keep);
                        if (prof) |p| p.mark(.attn);
                        if (keep.mix_branch != 0) try self.sumSlices(s.part, keep.mix_branch, true, n * dims, self.out_slices);
                        const rs = n * dims;
                        if (layer + 1 == self.m.layers.len and @import("cuda_batch_input.zig").NS(S).unreadTail(self)) break; // head(.none) reads none of these rows
                        if (hc.fuses(self, lw.mlp_hc, n, keep.mlp_hc)) {
                            try self.tri.hcWritebackNorm(s.h, s.h, s.pss, s.part, s.inj, s.dummy, s.dummy, lw.mlp_hc.scale.ptr, s.norm, eps, rs, n, dims, streams, 4, 1, 1, self.out_slices);
                            try hc.readoutNative(self, lw.mlp_hc, 0, n);
                        } else {
                            try self.tri.hcWriteback(s.h, s.h, s.pss, s.part, "*fp32", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", rs, n, dims, streams, 4, 1, 1, self.out_slices);
                            try self.readoutKeep(lw.mlp_hc, 0, n, keep.mlp_hc);
                        }
                        if (prof) |p| p.mark(.readout);
                        try self.moeBlockKeep(lw, keep);
                        try self.moeAdds(layer, keep);
                        if (prof) |p| p.mark(.moe);
                        self.pending = layer;
                    }
                    try self.head(logits_host);
                }

                pub fn complete(self: *Self) !void {
                    if (self.m.collective) |c| return c.finish(self.stream);
                    try self.stream.synchronize();
                }
                /// Column tiles keep their own reduction order; each gathered row restores global vocabulary order.
                pub fn projectHead(self: *Self, out: u64, n: usize) !void {
                    return @import("cuda_batch_head.zig").NS(S).projectHead(self, out, n);
                }
                /// After a layer's experts, when something keeps its output: slots' fp32 sum, adds, branch.
                pub fn moeAdds(self: *Self, layer: usize, keep: LayerKeep) !void {
                    return @import("cuda_batch_moe.zig").NS(S).moeAdds(self, layer, keep);
                }
                pub fn head(self: *Self, logits_host: ?[]u8) !void {
                    return @import("cuda_batch_head.zig").NS(S).head(self, logits_host);
                }
            };
        }
    };
}
