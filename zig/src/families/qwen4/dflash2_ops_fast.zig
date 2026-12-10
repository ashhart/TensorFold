//! Mega-fused NAX Q8 DFlash2 absorb + forwardBlock fast path for Qwen4 Metal.
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const dw = @import("qwen27_dflash").weights;

/// In-frame Layer-39 MTP Step-1 callback sharing DFlash2's command buffer and Q4 draft head.
pub fn PendingMtp(comptime Buffer: type) type {
    return struct {
        ctx: *anyopaque,
        encode: *const fn (ctx: *anyopaque, dst_buf: Buffer, dst_off: usize) anyerror!void,
        commit: *const fn (ctx: *anyopaque) anyerror!void,
        abort: *const fn (ctx: *anyopaque) void,
        out_ids: []u32,
        out_vals: []f32,
        succeeded: *bool,
    };
}

pub fn hasMega(comptime E: type, comptime K: type) bool {
    return @hasDecl(E.Gpu, "NaxEngine") and (E.Gpu.NaxEngine != void) and @hasDecl(K, "hasMegaFused");
}

pub fn Mega(comptime E: type, comptime K: type) type {
    if (!hasMega(E, K)) {
        return struct {
            pub const Weights = struct {
                pub fn deinit(_: @This()) void {}
            };
            pub fn init(_: anytype, _: *const dw.Graph) ?Weights {
                return null;
            }
            pub fn appendBlockFast(_: anytype, _: *const dw.Graph, _: op.Context, _: op.View, _: []const u64, _: op.Context, _: u32, _: u32) !?op.Lattice {
                return null;
            }
        };
    }
    const NaxEng = E.Gpu.NaxEngine;
    return struct {
        pub const Layer = struct {
            aconv: NaxEng.Weight,
            qkv: NaxEng.Weight,
            o: NaxEng.Weight,
            mconv: NaxEng.Weight,
            gu: NaxEng.Weight,
            down: NaxEng.Weight,
            fn deinit(ml: @This()) void {
                ml.aconv.deinit();
                ml.qkv.deinit();
                ml.o.deinit();
                ml.mconv.deinit();
                ml.gu.deinit();
                ml.down.deinit();
            }
        };
        pub const Weights = struct {
            fusion: NaxEng.Weight,
            kv_all5: NaxEng.Weight,
            hidden_proj: NaxEng.Weight,
            layers: [5]Layer,
            pub fn deinit(mw: @This()) void {
                mw.fusion.deinit();
                mw.kv_all5.deinit();
                mw.hidden_proj.deinit();
                for (mw.layers) |ml| ml.deinit();
            }
        };

        pub fn init(o: anytype, g: *const dw.Graph) ?Weights {
            if (!o.k.hasMegaFused()) return null;
            if (o.e.gpu.nax_q8.naxEngine() == null) return null;
            const c = g.config;
            if (c.layers != 5 or c.heads != 16 or c.kv_heads != 2 or c.head_dim != 128 or c.hidden != 2048 or c.intermediate != 6144) return null;
            if ((c.dynamicWidth() & 31) != 0 or (c.rank & 31) != 0) return null;
            const dev = o.e.backend.device;
            const fusion = NaxEng.packBf16ConcatToQ8(dev, &.{.{ .bytes = g.fusion.bytes, .n = @intCast(g.fusion.shape[0]) }}, @intCast(g.fusion.shape[1])) catch return null;
            errdefer fusion.deinit();
            var kv_srcs: [10]NaxEng.Bf16Src = undefined;
            for (0..5) |i| {
                kv_srcs[i * 2] = .{ .bytes = g.layers[i].attention.k.bytes, .n = @intCast(g.layers[i].attention.k.shape[0]) };
                kv_srcs[i * 2 + 1] = .{ .bytes = g.layers[i].attention.v.bytes, .n = @intCast(g.layers[i].attention.v.shape[0]) };
            }
            const kv_all5 = NaxEng.packBf16ConcatToQ8(dev, &kv_srcs, c.hidden) catch return null;
            errdefer kv_all5.deinit();
            const hidden_proj = NaxEng.packBf16ConcatToQ8(dev, &.{.{ .bytes = g.hidden_projection.bytes, .n = @intCast(g.hidden_projection.shape[0]) }}, c.hidden) catch return null;
            errdefer hidden_proj.deinit();
            var layers: [5]Layer = undefined;
            var made: usize = 0;
            errdefer for (layers[0..made]) |ml| ml.deinit();
            for (0..5) |i| {
                const l = g.layers[i];
                const aconv = NaxEng.packBf16ConcatToQ8(dev, &.{.{ .bytes = l.attention_conv.projection.bytes, .n = @intCast(l.attention_conv.projection.shape[0]) }}, c.hidden) catch return null;
                errdefer aconv.deinit();
                const qkv = NaxEng.packBf16ConcatToQ8(dev, &.{
                    .{ .bytes = l.attention.q.bytes, .n = @intCast(l.attention.q.shape[0]) },
                    .{ .bytes = l.attention.k.bytes, .n = @intCast(l.attention.k.shape[0]) },
                    .{ .bytes = l.attention.v.bytes, .n = @intCast(l.attention.v.shape[0]) },
                }, c.hidden) catch return null;
                errdefer qkv.deinit();
                const o_w = NaxEng.packBf16ConcatToQ8(dev, &.{.{ .bytes = l.attention.o.bytes, .n = @intCast(l.attention.o.shape[0]) }}, @intCast(l.attention.o.shape[1])) catch return null;
                errdefer o_w.deinit();
                const mconv = NaxEng.packBf16ConcatToQ8(dev, &.{.{ .bytes = l.mlp_conv.projection.bytes, .n = @intCast(l.mlp_conv.projection.shape[0]) }}, c.hidden) catch return null;
                errdefer mconv.deinit();
                const gu = NaxEng.packBf16ConcatToQ8(dev, &.{
                    .{ .bytes = l.mlp.gate.bytes, .n = @intCast(l.mlp.gate.shape[0]) },
                    .{ .bytes = l.mlp.up.bytes, .n = @intCast(l.mlp.up.shape[0]) },
                }, c.hidden) catch return null;
                errdefer gu.deinit();
                const dn = NaxEng.packBf16ConcatToQ8(dev, &.{.{ .bytes = l.mlp.down.bytes, .n = @intCast(l.mlp.down.shape[0]) }}, @intCast(l.mlp.down.shape[1])) catch return null;
                layers[i] = .{ .aconv = aconv, .qkv = qkv, .o = o_w, .mconv = mconv, .gu = gu, .down = dn };
                made += 1;
            }
            std.log.info("qwen4 dflash2: mega-fused NAX Q8 drafter active (5 layers)", .{});
            return .{ .fusion = fusion, .kv_all5 = kv_all5, .hidden_proj = hidden_proj, .layers = layers };
        }

        pub fn appendBlockFast(
            o: anytype,
            g: *const dw.Graph,
            context: op.Context,
            taps: op.View,
            positions: []const u64,
            next: op.Context,
            anchor: u32,
            block: u32,
        ) !?op.Lattice {
            const T = @TypeOf(o.taps);
            const mw = o.mega orelse return null;
            const eng = o.e.gpu.nax_q8.naxEngine() orelse return null;
            const c = g.config;
            if (block < 2 or block > 16 or positions.len == 0 or positions.len > @import("dflash2_ops.zig").absorb_rows) return null;
            if (anchor >= c.vocab or next.end - next.begin > c.span() - 1) return error.BadDraftContext;
            if (context.cache == 0 or context.begin > context.end or next.cache != context.cache or next.end != context.end + positions.len) return error.BadDraftContext;
            for (positions, 0..) |pos, idx| if (pos != context.end + idx or pos >= next.end) return error.BadCommittedTaps;
            try taps.check(@intCast(positions.len), c.tapWidth(), .bf16);

            const pm_opt = o.pending_mtp;
            o.pending_mtp = null;
            const frame = try o.openFrame();
            defer o.closeFrame(frame);
            const transaction = try o.openContext(context);
            errdefer o.abortContext(transaction);
            const x_cache = try o.cacheRef(transaction);
            const cmds = o.e.backend.commands orelse return error.Qwen4CommandSessionMissing;

            // Absorb newly committed target taps into all 5 draft KV caches.
            const n = positions.len;
            const taps_t = try o.viewTensor(taps);
            const fus_out = try o.takeBuf(n, c.hidden);
            eng.encodeDense(try cmds.encoder(), mw.fusion, taps_t.buffer, taps_t.offset, fus_out.buffer, fus_out.offset, n, c.hidden, true);
            const hid_n = try o.takeBuf(n, c.hidden);
            try o.k.rms(fus_out, try o.vecWeight(g.hidden_norm), 1, c.hidden, c.eps, hid_n);
            const kv5 = try o.takeBuf(n, 5 * 2 * c.kvWidth());
            eng.encodeDense(try cmds.encoder(), mw.kv_all5, hid_n.buffer, hid_n.offset, kv5.buffer, kv5.offset, n, 5 * 2 * c.kvWidth(), true);
            var knorms: [5]T = undefined;
            for (0..5) |li| knorms[li] = try o.vecWeight(g.layers[li].attention.k_norm);
            try o.k.absorbScatterAll5(kv5, positions, c.theta, o.cap, c.eps, knorms, x_cache.keys[0..5], x_cache.values[0..5]);
            try o.stageContext(transaction, frame, next);

            // Mega-fused 5-layer draft block forward pass.
            var ids: [16]u32 = @splat(c.mask);
            ids[0] = anchor;
            var bpos: [16]u64 = undefined;
            for (0..block) |bi| bpos[bi] = next.end + bi;
            var gops_ = o.gpuOps();
            var hidden = try gops_.embed(ids[0..block], c.hidden, 1);
            var xn = try o.takeBuf(block, c.hidden);
            try o.k.rms(hidden, try o.vecWeight(g.layers[0].input_norm), 1, c.hidden, c.eps, xn);

            var final_normed: T = undefined;
            for (0..5) |i| {
                const lyr = g.layers[i];
                const ml = mw.layers[i];
                const dyn_a = try o.takeBuf(block, c.dynamicWidth());
                eng.encodeDense(try cmds.encoder(), ml.aconv, xn.buffer, xn.offset, dyn_a.buffer, dyn_a.offset, block, c.dynamicWidth(), true);
                const a_in = try o.takeBuf(block, c.hidden);
                try o.k.conv(xn, dyn_a, try o.baseWeight(lyr.attention_conv.base), null, 0, c.group, block, a_in);
                const qkv = try o.takeBuf(block, c.qWidth() + 2 * c.kvWidth());
                eng.encodeDense(try cmds.encoder(), ml.qkv, a_in.buffer, a_in.offset, qkv.buffer, qkv.offset, block, c.qWidth() + 2 * c.kvWidth(), true);
                const q_buf = try o.takeBuf(block, c.qWidth());
                const k_buf = try o.takeBuf(block, c.kvWidth());
                const v_buf = try o.takeBuf(block, c.kvWidth());
                try o.k.qkNormRope(qkv, bpos[0..block], c.theta, try o.vecWeight(lyr.attention.q_norm), try o.vecWeight(lyr.attention.k_norm), q_buf, k_buf, v_buf, c.eps);
                const att_out = try o.takeBuf(block, c.qWidth());
                const window = c.layerWindow(@intCast(i));
                const begin_ = @max(next.begin, next.end -| (@as(u64, window) - 1));
                try o.k.attend(.{
                    .q = q_buf,
                    .k = k_buf,
                    .v = v_buf,
                    .keys = x_cache.keys[i],
                    .values = x_cache.values[i],
                    .cap = o.cap,
                    .begin = begin_,
                    .end = next.end,
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .dim = c.head_dim,
                    .window = window - 1,
                    .causal = c.causal,
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
                }, &o.scratch, att_out);
                const o_out = try o.takeBuf(block, c.hidden);
                eng.encodeDense(try cmds.encoder(), ml.o, att_out.buffer, att_out.offset, o_out.buffer, o_out.offset, block, c.hidden, true);
                const hid_a = try o.takeBuf(block, c.hidden);
                const post = try o.takeBuf(block, c.hidden);
                try o.k.conv1ResNorm(o_out, dyn_a, try o.baseWeight(lyr.attention_conv.base), hidden, try o.vecWeight(lyr.post_norm), hid_a, post, c.group, block, 1, 0, c.eps);
                hidden = hid_a;

                const dyn_m = try o.takeBuf(block, c.dynamicWidth());
                eng.encodeDense(try cmds.encoder(), ml.mconv, post.buffer, post.offset, dyn_m.buffer, dyn_m.offset, block, c.dynamicWidth(), true);
                const m_in = try o.takeBuf(block, c.hidden);
                try o.k.conv(post, dyn_m, try o.baseWeight(lyr.mlp_conv.base), null, 0, c.group, block, m_in);
                const act = try o.takeBuf(block, c.intermediate);
                eng.encodeGuSwiglu(try cmds.encoder(), ml.gu, m_in.buffer, m_in.offset, act.buffer, act.offset, block, true);
                const dn_out = try o.takeBuf(block, c.hidden);
                eng.encodeDense(try cmds.encoder(), ml.down, act.buffer, act.offset, dn_out.buffer, dn_out.offset, block, c.hidden, true);
                const hid_m = try o.takeBuf(block, c.hidden);
                if (i < 4) {
                    const xn_next = try o.takeBuf(block, c.hidden);
                    try o.k.conv1ResNorm(dn_out, dyn_m, try o.baseWeight(lyr.mlp_conv.base), hidden, try o.vecWeight(g.layers[i + 1].input_norm), hid_m, xn_next, c.group, block, 1, 0, c.eps);
                    hidden = hid_m;
                    xn = xn_next;
                } else {
                    const use_pm = (pm_opt != null and block <= 16 and c.topk <= 16 and comptime (@hasDecl(K, "encodeTopkInFrame") and @hasDecl(K, "readTopkResult")));
                    final_normed = try o.takeBuf(if (use_pm) block else block - 1, c.hidden);
                    const df_norm = try final_normed.subRows(0, block - 1);
                    try o.k.conv1ResNorm(dn_out, dyn_m, try o.baseWeight(lyr.mlp_conv.base), hidden, try o.vecWeight(g.norm), hid_m, df_norm, c.group, block, 1, 1, c.eps);
                }
            }

            // Optional in-frame Layer-39 MTP Step 1 sharing the open command buffer and Q4 draft head.
            const df_final = try final_normed.subRows(0, block - 1);
            var mtp_encoded = false;
            errdefer if (mtp_encoded) if (pm_opt) |pm| pm.abort(pm.ctx);
            if (pm_opt) |pm| {
                if (block <= 16 and c.topk <= 16 and comptime (@hasDecl(K, "encodeTopkInFrame") and @hasDecl(K, "readTopkResult"))) {
                    const dst_off = final_normed.offset + @as(usize, block - 1) * @as(usize, c.hidden) * 2;
                    if (pm.encode(pm.ctx, final_normed.buffer, dst_off)) |_| {
                        mtp_encoded = true;
                    } else |_| {
                        pm.abort(pm.ctx);
                    }
                }
            }

            // Concurrent selector hidden_projection (NAX Q8) and shared draft_head (Q4) before top-k.
            const projected = try o.takeBuf(block - 1, c.rank);
            eng.encodeDense(try cmds.encoder(), mw.hidden_proj, df_final.buffer, df_final.offset, projected.buffer, projected.offset, block - 1, c.rank, false);
            const head_in = if (mtp_encoded) final_normed else df_final;
            const head_mat = o.draft_head orelse o.e.model.head;
            const logits = if (comptime @hasDecl(K, "projectNoBarrier"))
                (try o.k.projectNoBarrier(head_mat, head_in, &o.scratch)) orelse try o.projectMatrix(head_mat, head_in)
            else
                try o.projectMatrix(head_mat, head_in);
            (try cmds.encoder()).barrier();

            if (mtp_encoded) {
                if (comptime @hasDecl(K, "encodeTopkInFrame") and @hasDecl(K, "readTopkResult")) {
                    const pm = pm_opt.?;
                    const df_rows: usize = block - 1;
                    const tot_rows: usize = block;
                    var lat: op.Lattice = .{
                        .gpa = o.a,
                        .depth = @intCast(df_rows),
                        .topk = c.topk,
                        .rank = c.rank,
                        .candidates = try o.a.alloc(u32, df_rows * c.topk),
                        .unary = undefined,
                        .projected = undefined,
                    };
                    errdefer o.a.free(lat.candidates);
                    lat.unary = try o.a.alloc(f32, lat.candidates.len);
                    errdefer o.a.free(lat.unary);
                    lat.projected = try o.a.alloc(f32, df_rows * c.rank);
                    errdefer o.a.free(lat.projected);

                    try o.k.encodeTopkInFrame(logits, c.topk);
                    try o.submitFrame();
                    try pm.commit(pm.ctx);
                    mtp_encoded = false;
                    try o.e.backend.drain();

                    var all_ids: [16 * 16]u32 = undefined;
                    var all_vals: [16 * 16]f32 = undefined;
                    const total_k = tot_rows * @as(usize, c.topk);
                    try o.k.readTopkResult(tot_rows, logits.width, c.topk, all_ids[0..total_k], all_vals[0..total_k]);
                    const df_k = df_rows * @as(usize, c.topk);
                    @memcpy(lat.candidates, all_ids[0..df_k]);
                    @memcpy(lat.unary, all_vals[0..df_k]);
                    const kk_copy = @min(@as(usize, c.topk), @min(pm.out_ids.len, pm.out_vals.len));
                    @memcpy(pm.out_ids[0..kk_copy], all_ids[df_k..][0..kk_copy]);
                    @memcpy(pm.out_vals[0..kk_copy], all_vals[df_k..][0..kk_copy]);
                    pm.succeeded.* = true;

                    const raw = try o.a.alloc(u16, lat.projected.len);
                    defer o.a.free(raw);
                    try o.e.backend.read(projected.buffer, projected.offset, std.mem.sliceAsBytes(raw));
                    for (lat.projected, raw) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
                    var hash: std.hash.Wyhash = .init(o.digest);
                    for ([_][]const u8{ std.mem.sliceAsBytes(lat.candidates), std.mem.sliceAsBytes(lat.unary), std.mem.sliceAsBytes(raw) }) |bytes| hash.update(bytes);
                    o.digest = hash.final();
                    try lat.check(c);
                    o.abortContext(transaction);
                    return lat;
                }
            }

            const head_v: op.Head = .{ .logits = try o.makeView(logits) };
            const proj_v = try o.makeView(projected);
            var lat = try o.readLattice(frame, head_v, proj_v, c);
            errdefer lat.deinit();
            try lat.check(c);
            o.abortContext(transaction);
            return lat;
        }
    };
}

/// The drafter's Source on an adapter's lanes: a stream's slot names its draft caches and the tap rows it reads.
pub fn Bound(comptime O: type, comptime A: type, comptime L: type) type {
    return struct {
        const Self = @This();
        ops: *O,
        adapter: *A,
        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn slot(b: *Self, s: *L.Stream) !*const O.Slot {
            return (try b.adapter.find(s)).slot orelse error.DFlash2NoSlot;
        }
        fn taps(p: *anyopaque, s: *L.Stream, start: u64, count: u32) !op.View {
            const b = of(p);
            return b.ops.tapView(try b.slot(s), start, count);
        }
        fn tapsRows(p: *anyopaque, s: *L.Stream, start: u64, rows: []const u32) !op.View {
            const b = of(p);
            return b.ops.tapViewRows(try b.slot(s), start, @intCast(rows.len), rows);
        }
        fn cache(p: *anyopaque, s: *L.Stream) !u64 {
            const b = of(p);
            const at = try b.slot(s);
            const slots = b.ops.e.slots;
            return b.ops.reset((@intFromPtr(at) - @intFromPtr(slots.ptr)) / @sizeOf(O.Slot));
        }
        fn appendBlockFastCb(p: *anyopaque, g: *const dw.Graph, context: op.Context, taps_v: op.View, positions: []const u64, next: op.Context, anchor: u32, block: u32) !?op.Lattice {
            return of(p).ops.appendBlockFast(g, context, taps_v, positions, next, anchor, block);
        }
        pub fn source(b: *Self) @import("dflash2_drafter.zig").Source(L) {
            return .{ .ptr = b, .taps = taps, .taps_rows = tapsRows, .cache = cache, .append_block_fast = appendBlockFastCb };
        }
    };
}
