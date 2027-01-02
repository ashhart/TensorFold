//! One ordered HIP stream owns the shared scratch. Verification and decode always use the same narrow reductions.
const hip = @import("hip");
const host = @import("host.zig");
const c = host.config;
const abi = host.abi;
const inv = host.inventory;
const Round = host.plan.Round;
const Grid = abi.Grid;
const Ops = @import("ops.zig").Ops;
pub const hidden_bytes = c.hidden * 2;

pub const Pass = struct {
    ops: *const Ops,
    stream: hip.Stream,
    cache: *const host.state.State,
    work: *const host.scratch.Scratch,
    model: *const inv.Model,
    matrix: bool,
    shortlist: bool = false,

    fn wmma(p: Pass, rows: u32) bool {
        return p.matrix and rows > abi.log_rows;
    }

    fn project(p: Pass, x: u64, w: u64, y: u64, args: abi.DenseArgs, comptime fp32: bool) !void {
        // Only complete groups of 16 used WMMA. Give a trailing group its own parallel GEMV grid.
        const rows = if (p.wmma(args.rows) and args.N >= 16) args.rows & ~@as(u32, 15) else 0;
        if (rows != 0) {
            var tile = args;
            tile.rows = rows;
            const op = if (fp32) .nc_dense_f32_wmma else .nc_dense_bf16_wmma;
            try p.ops.run(op, p.stream, Grid.dense(tile, true), .{ x, w, y, tile });
        }
        if (rows < args.rows) {
            var tail = args;
            tail.rows -= rows;
            const x0 = x + @as(u64, rows) * args.x_stride * 2;
            const y0 = y + @as(u64, rows) * args.y_stride * (if (fp32) 4 else 2);
            const op = if (fp32) .nc_dense_f32 else .nc_dense_bf16;
            try p.ops.run(op, p.stream, Grid.dense(tail, false), .{ x0, w, y0, tail });
        }
    }

    fn dense(p: Pass, x: u64, m: inv.Matrix, y: u64, rows: u32) !void {
        try p.project(x, m.data, y, m.args(rows), false);
    }

    fn concat(p: Pass, mats: []const inv.Matrix, y: u64, rows: u32, first: usize) !void {
        const x = try p.work.ref(.x_mixer);
        for (mats[first..], first..) |m, i| {
            const proj = try inv.projection(mats, i, rows);
            try p.project(x, m.data, y + proj.offset, proj.args, false);
        }
    }

    fn gdp(p: Pass, r: Round, index: u32, g: *const inv.Gdp) !void {
        const sc = p.work;
        const x = try sc.ref(.qkvg);
        const y = try sc.ref(.gdp_y);
        const tmp = try sc.ref(.gdp_work);
        const state = try p.cache.layout.gdpState(index, p.cache.base, tmp);
        const s = p.stream;
        try p.concat(&g.qkvg, x, r.rows, 0);
        if (p.matrix and r.chunk != null) {
            const a = r.chunk.?.args;
            const grid = Grid.gdpChunk(a.nc);
            const u = try sc.ref(.gdp_u);
            try p.ops.run(.tf_nc_gdp_chunk_qkv, s, grid, .{ x, tmp, state, g.weights, a });
            try p.ops.run(.tf_nc_gdp_chunk_wy, s, grid, .{ tmp, a });
            try p.ops.run(.tf_nc_gdp_chunk_recur, s, Grid.gdp_recur, .{ x, tmp, u, state, a });
            try p.ops.run(.tf_nc_gdp_onorm, s, Grid.gdpNorm(r.rows), .{ u, g.weights.o_norm, y, a.eps, a.h_num });
        } else {
            try p.ops.run(.tf_nc_gdp_dec, s, Grid.gdpDecode(r.nseg), .{ x, y, try sc.ref(.gseg), state, g.weights, .{} });
        }
        try p.dense(y, g.wo, try sc.ref(.m_out), r.rows);
    }

    fn selectKeys(p: Pass, d: host.plan.Dsa, w: *const inv.Dsa, cache: abi.DsaState, mr: u64, x: u64) !void {
        const sc = p.work;
        const qn = try sc.ref(.ix_qn);
        try p.ops.run(.tf_layer_norm_bf16, p.stream, Grid.row(d.args.rows), .{
            x, w.q_input_norm_w, w.q_input_norm_b, qn, c.hidden, 1e-6,
        });
        try p.dense(qn, w.wq_b, try sc.ref(.ix_q), d.args.rows);
        try p.dense(x, w.weights_proj, try sc.ref(.ix_w), d.args.rows);
        var batches = d.batches();
        while (try batches.nextIndex()) |batch| {
            try p.ops.select(p.stream, batch, try sc.indexRefs(cache, batch.args, mr));
        }
    }

    /// Write every KV and index key. Only the suffix at first needs attention; null publishes keys alone.
    fn dsa(p: Pass, r: Round, index: u32, w: *const inv.Dsa, rows: u64, first: ?u32) !void {
        const sc = p.work;
        const s = p.stream;
        const qkv = try sc.ref(.dsa_qkv);
        const cache = try p.cache.layout.dsaState(index, p.cache.base);
        var d = try r.dsa(cache.slot_keys, p.matrix);
        try p.concat(&w.qkv, qkv, r.rows, @intFromBool(first == null));
        try p.ops.run(.tf_nc_dsa_kv_ix_write, s, Grid.row(r.rows), .{
            qkv, cache.kv, w.k_norm_w, w.k_norm_b, cache.ix, rows, d.args,
        });
        const skip = first orelse return;
        d.args.rows -= skip;
        const a = d.args;
        const grid = Grid.row(a.rows);
        const mr = rows + @as(u64, skip) * @sizeOf(abi.DsaRow);
        const x = qkv + @as(u64, skip) * abi.dsa_stride * 2;
        const y = try sc.ref(.dsa_y);
        const idx = try sc.ref(.topk_idx);
        if (a.use_sparse != 0) try p.selectKeys(d, w, cache, mr, try sc.ref(.x_mixer) + @as(u64, skip) * hidden_bytes);
        switch (d.kernel) {
            .direct => try p.ops.run(.tf_nc_dsa_mqa_direct, s, grid, .{ x, cache.kv, mr, idx, y, a }),
            .prefill => try p.ops.run(.tf_nc_dsa_mqa_prefill, s, grid, .{ x, cache.kv, mr, idx, y, a }),
            .split => {
                const f = try sc.ref(.dsa_partial);
                try p.ops.run(.tf_nc_dsa_mqa_attend, s, Grid.attend(a.rows, a.splits), .{ x, cache.kv, mr, idx, f, a });
                try p.ops.run(.tf_nc_dsa_mqa_merge, s, Grid.merge(a.rows), .{ f, y, a });
            },
        }
        try p.dense(y, w.wo, try sc.ref(.m_out), a.rows);
    }

    fn ffn(p: Pass, rows: u32, w: inv.Ffn, act: u64, y: u64) !void {
        try p.dense(try p.work.ref(.x_ffn), w.w1, act, rows);
        try p.dense(act, w.w2, y, rows);
    }

    fn experts(p: Pass, rows: u32, table: u64, norm: u64) !void {
        const sc = p.work;
        const s = p.stream;
        const a = abi.XpArgs.w1(rows);
        const b = abi.XpArgs.w2(rows);
        const x = try sc.ref(.lat_in);
        const act = try sc.ref(.xp_act);
        const out = try sc.ref(.xp_out);
        const ids = try sc.ref(.tids);
        const tiled = p.wmma(rows);
        const up = Grid.xp(.w1, rows, tiled);
        const down = Grid.xp(.w2, rows, tiled);
        const where = if (tiled) try sc.ref(.where) else 0;
        if (tiled) {
            const offsets = try sc.ref(.offsets);
            const tiles = try sc.ref(.tiles);
            const n = try sc.ref(.n_tiles);
            const sorted = try sc.ref(.x_sorted);
            try p.ops.run(.nc_route_plan, s, Grid.route_plan, .{ ids, offsets, tiles, n, a });
            try p.ops.run(.nc_xp_gather_x, s, Grid.gather_x, .{ x, ids, offsets, where, sorted, a });
            try p.ops.run(.nc_xp_w1_wmma, s, up, .{ sorted, table, tiles, n, act, a });
            try p.ops.run(.nc_xp_w2_wmma, s, down, .{ act, table, tiles, n, out, b });
        } else {
            try p.ops.run(.nc_xp_w1, s, up, .{ x, table, ids, act, a });
            try p.ops.run(.nc_xp_w2, s, down, .{ act, table, ids, out, b });
        }
        try p.ops.run(.nc_xp_w2_combine, s, Grid.row(rows), .{
            out, where, try sc.ref(.tw), norm, try sc.ref(.lat_norm), b, 1e-5,
        });
    }

    fn moe(p: Pass, rows: u32, m: *const inv.Moe) !void {
        const sc = p.work;
        const pre = try sc.ref(.x_shortcut);
        const router = try sc.ref(.rlogits);
        try p.project(pre, m.gate.data, router, m.gate.args(rows), true);
        try p.dense(pre, m.down, try sc.ref(.lat_in), rows);
        try p.ops.run(.nc_router_topk, p.stream, Grid.router(rows), .{
            router, m.router_biases, try sc.ref(.tids), try sc.ref(.tw), .{},
        });
        try p.experts(rows, m.table, m.norm);
        try p.dense(try sc.ref(.lat_norm), m.up, try sc.ref(.f_out), rows);
        try p.ffn(rows, m.shared, try sc.ref(.sh_act), try sc.ref(.s_out));
    }

    fn block(p: Pass, r: Round, b: *const inv.Block, streams: u64) !void {
        const sc = p.work;
        const s = p.stream;
        const grid = Grid.row(r.rows);
        const dual = b.ffn == .moe;
        const conn = b.attn_conn;
        const read: abi.WideFastArgs = .{
            .rows = r.rows,
            .f1 = conn.rd,
            .flags = if (dual) 2 else 0,
            .f2 = if (dual) b.ffn.moe.shortcut_read.? else @splat(0),
        };
        // Both reads precede the mixer. Only the shared expert uses the subsequent residual.
        try p.ops.run(.nc_wide_read_norm, s, grid, .{
            streams,                                  b.attn_norm, try sc.ref(.x_mixer), if (dual) b.ffn.moe.pre_norm else 0,
            if (dual) try sc.ref(.x_shortcut) else 0, read,
        });
        switch (b.mixer) {
            .gdp => |*g| try p.gdp(r, b.spec.gdp_idx, g),
            .dsa => |*w| try p.dsa(r, b.spec.dsa_idx, w, try sc.ref(.mrows), 0),
        }
        const mixed = try sc.ref(.m_out);
        var write: abi.WideFastArgs = .{ .rows = r.rows, .ww = conn.ww, .rt = conn.rt };
        if (b.ffn == .none) return p.ops.run(.nc_wide_write, s, grid, .{ streams, mixed, 0, write });
        const ff = b.ffn_conn.?;
        write.f1 = ff.rd;
        try p.ops.run(.nc_wide_write_read, s, grid, .{
            streams, mixed, 0, b.ffn_norm.?, try sc.ref(.x_ffn), 0, 0, write,
        });
        const out = try sc.ref(.f_out);
        switch (b.ffn) {
            .none => unreachable,
            .dense => |w| try p.ffn(r.rows, w, try sc.ref(.dense_act), out),
            .moe => |*w| try p.moe(r.rows, w),
        }
        try p.ops.run(.nc_wide_write, s, grid, .{
            streams,                                                                    out, if (dual) try sc.ref(.s_out) else 0,
            .{ .rows = r.rows, .ww = ff.ww, .rt = ff.rt, .flags = @intFromBool(dual) },
        });
    }

    fn head(p: Pass, h: u64, rows: u32, logits: u32, lut: u64) !void {
        if (logits == 0) return;
        const matrix = p.model.head.output;
        var args = matrix.args(logits);
        if (lut != 0) {
            args.N = c.draft_vocab;
            args.y_stride = c.draft_vocab;
        }
        const x = h + @as(u64, rows - logits) * hidden_bytes;
        try p.ops.run(.nc_lm_head, p.stream, Grid.dense(args, false), .{ x, matrix.data, lut, try p.work.ref(.logits), args });
    }

    /// The caller has uploaded ids, GDP segments and DSA rows. Score only the requested trailing rows.
    pub fn target(p: Pass, r: Round, logits: u32) !void {
        const sc = p.work;
        try sc.layout.checkRound(r, logits);
        const streams = try sc.ref(.streams);
        const grid = Grid.row(r.rows);
        const h = try sc.ref(.h_final);
        const w = &p.model.head;
        try p.ops.run(.nc_embed_wide, p.stream, grid, .{ try sc.ref(.ids), w.embedding.data, streams, c.hidden, r.rows });
        for (&p.model.blocks) |*b| try p.block(r, b, streams);
        try p.ops.run(.nc_wide_read_norm, p.stream, grid, .{
            streams, w.norm, h, 0, 0, .{ .rows = r.rows, .f1 = w.read_sc },
        });
        try p.head(h, r.rows, logits, 0);
    }

    /// A single future-token layer, with its own KV arena and ordinary (not wide) residual.
    pub fn mtp(p: Pass, r: Round, h_in: u64, score: bool, output_row: u32) !void {
        const sc = p.work;
        const s = p.stream;
        const w = &(p.model.mtp orelse return error.MissingNemochonkMtp);
        try sc.layout.checkRound(r, @intFromBool(score));
        const grid = Grid.row(r.rows);
        const embeddings = try sc.ref(.streams);
        const cat = try sc.mtpRef(.cat);
        const residual = try sc.mtpRef(.residual);
        const x = try sc.ref(.x_mixer);
        if (output_row > sc.layout.rows - r.rows) return error.InvalidRound;
        const h_out = try sc.mtpRef(.h_out) + @as(u64, output_row) * hidden_bytes;
        try p.ops.run(.nc_embed_wide, s, grid, .{
            try sc.mtpRef(.sync_ids), p.model.head.embedding.data, embeddings, c.hidden, r.rows,
        });
        const pair = c.hidden * 2;
        try p.ops.run(.nc_rms_norm, s, grid, .{ embeddings, w.norm_e, cat, .{ .x_stride = 3 * c.hidden, .y_stride = pair } });
        try p.ops.run(.nc_rms_norm, s, grid, .{ h_in, w.norm_h, cat + hidden_bytes, .{ .y_stride = pair } });
        try p.dense(cat, w.linear, residual, r.rows);
        try p.ops.run(.nc_rms_norm, s, grid, .{ residual, w.attn_norm, x, .{} });
        // Only the last paired token seeds lookahead. Do not change the matrix regime of a wide call.
        const first = if (r.rows <= abi.log_rows) r.rows - 1 else 0;
        try p.dsa(r, c.dsa_count, &w.dsa, try sc.mtpRef(.mrows), if (score) first else null);
        if (!score) return;
        const n = r.rows - first;
        const tail = Grid.row(n);
        const offset = @as(u64, first) * hidden_bytes;
        const saved = residual + offset;
        try p.ops.run(.nc_rms_norm, s, tail, .{ saved, w.moe.pre_norm, try sc.ref(.x_shortcut), .{} });
        try p.ops.run(.nc_wide_write_read, s, tail, .{
            saved, try sc.ref(.m_out), 0, w.ffn_norm, try sc.ref(.x_ffn), 0, 0, .{ .rows = n, .flags = 4 },
        });
        try p.moe(n, &w.moe);
        try p.ops.run(.nc_wide_write_read, s, tail, .{
            saved, try sc.ref(.f_out), try sc.ref(.s_out), w.norm, h_out + offset, 0, 0, .{ .rows = n, .flags = 5 },
        });
        try p.head(h_out, r.rows, 1, if (p.shortlist) try sc.mtpRef(.draft_ids) else 0);
    }
};
