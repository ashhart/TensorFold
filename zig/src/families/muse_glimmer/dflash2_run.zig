//! Muse Glimmer 1.5 DFlash-2 execution: tap absorb, batched draft block, CUDA graphs, calibration.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const wts = @import("weights.zig");
const mdl = @import("model.zig");
const tp = @import("tp.zig");
const dc = @import("dflash2_config.zig");
const df = @import("dflash2.zig");

const dr = lanes.drafter;
const Drafter = df.Drafter;
const Lane = dc.Lane;
const PrepSeg = dc.PrepSeg;
const AttnSeg = dc.AttnSeg;
const TopkArgs = dc.TopkArgs;
const block = dc.block;
const draft_depth = dc.draft_depth;
const head_dim = dc.head_dim;
const num_layers = dc.num_layers;
const num_taps = dc.num_taps;
const attn_shared = dc.attn_shared;
const max_batch = dc.max_batch;
const absorb_rows = dc.absorb_rows;
const max_pieces = dc.max_pieces;
const windows = dc.windows;
const int = dc.int;
const ceil = dc.ceil;
const selWalk = dc.selWalk;

fn project(self: *const Drafter, w: wts.Proj, x_in: u64, out: u64, rows: usize, prompt_mode: bool) !void {
    const lin = self.tk.linear();
    if (prompt_mode and w == .nvfp4 and rows > 16) {
        return lin.prompt(self.s, w, .{ .x = x_in, .part = self.part }, out, rows);
    }
    var at: usize = 0;
    while (at < rows) : (at += 128) {
        const n = @min(128, rows - at);
        try lin.decode(self.s, w, .{ .x = x_in + at * w.inputs() * 2, .part = self.part }, out + at * w.outputs() * 2, n);
    }
}

fn projectMany(self: *const Drafter, ws: []const wts.Proj, x_in: u64, outs: []const u64, rows: usize) !void {
    const lin = self.tk.linear();
    try lin.decodeMany(self.s, ws, .{ .x = x_in, .part = self.part }, outs, rows);
}

fn launchAddNorm(self: *const Drafter, resid: u64, branch: u64, w: u64, out: u64, rows: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ resid, branch, w, out }) |v| a.add(v);
    a.add(int(rows));
    a.add(int(self.cfg.hidden));
    a.add(self.cfg.eps);
    try cuda.launch.launch(self.dk.add_norm, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.s, &a);
}

fn launchConv(self: *const Drafter, x_in: u64, base: u64, out: u64, rows: usize, side: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x_in, self.dyn, base, out }) |v| a.add(v);
    a.add(int(rows));
    a.add(int(self.cfg.hidden));
    a.add(int(self.cfg.block_size));
    a.add(int(self.cfg.hidden / self.cfg.conv_g));
    a.add(int(side));
    a.add(int(self.cfg.conv_k));
    try cuda.launch.launch(self.dk.conv, .{ .grid = .{ .x = ceil(self.cfg.hidden, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, self.s, &a);
}

fn packKv(self: *const Drafter, k_src: u64, v_src: u64, rows: usize) !void {
    const kvw_bytes: usize = self.kv_heads * head_dim * 2;
    const cp_k: cuda.abi.Memcpy2D = .{
        .src = k_src,
        .src_pitch = kvw_bytes,
        .dst = self.kv_pack,
        .dst_pitch = 2 * kvw_bytes,
        .width = kvw_bytes,
        .height = rows,
    };
    const cp_v: cuda.abi.Memcpy2D = .{
        .src = v_src,
        .src_pitch = kvw_bytes,
        .dst = self.kv_pack + kvw_bytes,
        .dst_pitch = 2 * kvw_bytes,
        .width = kvw_bytes,
        .height = rows,
    };
    try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_k, self.s.handle), "cuMemcpy2DAsync");
    try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_v, self.s.handle), "cuMemcpy2DAsync");
}

fn launchPrep(self: *const Drafter, src: u64, qw: u64, kw: u64, segs: u64, nsegs: usize, q_out: u64, rows: usize, heads: usize, kv_heads: usize, stride: usize, q_off: usize, k_off: usize, v_off: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ src, qw, kw, self.inv, segs }) |v| a.add(v);
    a.add(int(nsegs));
    a.add(q_out);
    a.add(int(rows));
    a.add(int(heads));
    a.add(int(kv_heads));
    a.add(int(stride));
    a.add(int(q_off));
    a.add(int(k_off));
    a.add(int(v_off));
    a.add(int(self.cfg.ringRows()));
    a.add(@as(c_int, 1)); // rope on
    a.add(self.cfg.eps);
    try cuda.launch.launch(self.dk.prep, .{ .grid = .{ .x = ceil(heads + kv_heads, 8), .y = @intCast(rows) }, .block = .{ .x = 256 } }, self.s, &a);
}

fn absorbWires(self: *Drafter, wires: []const tp.AbsorbWire) !void {
    const width: usize = num_taps * self.cfg.hidden * 2;
    for (wires) |w| {
        if (w.lane_id >= self.by_id.items.len) return error.DraftStreamUnknown;
        const l = self.by_id.items[w.lane_id];
        const ring_base = self.m.tapRing(w.slot) orelse return error.NoTaps;
        const end = w.start + w.rows;
        var at: u64 = w.keep_from;
        while (at < end) {
            const row: usize = @intCast((w.offset + (at - w.start)) % mdl.tap_rows);
            const n: usize = @intCast(@min(end - at, @min(mdl.tap_rows - row, absorb_rows)));
            if (self.abs_rows + n > absorb_rows or self.pieces.items.len == max_pieces) try flushAbsorb(self);
            try project(self, self.fc, ring_base + row * width, self.fcx + self.abs_rows * self.cfg.hidden * 2, n, true);
            self.pieces.appendAssumeCapacity(.{ .lane = l, .begin = self.abs_rows, .pos = at });
            self.abs_rows += n;
            at += n;
        }
    }
    try flushAbsorb(self);
}

pub fn workerAbsorb(self: *Drafter, wires: []const tp.AbsorbWire) !void {
    try absorbWires(self, wires);
}

pub fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
    const self = Drafter.cast(ptr);
    const width: usize = num_taps * self.cfg.hidden * 2;
    const tap_base = if (self.m.tap_buf) |b| b.ptr else return error.NoTaps;
    const ring_stride = mdl.tap_rows * width;
    const wires = try self.gpa.alloc(tp.AbsorbWire, items.len);
    defer self.gpa.free(wires);
    for (items, wires) |it, *w| {
        const l = self.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
        if (it.rows != null) return error.DraftTreesUnsupported;
        const f = it.features;
        if (f.space != .device or f.dtype != .bf16 or f.row_bytes != width) return error.DraftFeaturesUnsupported;
        if (it.start > l.end or l.end == 0) l.from = it.start;
        const end = it.start + f.rows;
        var keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| (self.cfg.window + self.cfg.block_size)) else it.start;
        if (f.rows > mdl.tap_rows) keep_from = @max(keep_from, end - mdl.tap_rows);
        if (keep_from > it.start) l.from = @max(l.from, keep_from);
        const slot: u32 = @intCast((f.buffer - tap_base) / ring_stride);
        w.* = .{
            .lane_id = l.id,
            .slot = slot,
            .rows = f.rows,
            .start = it.start,
            .keep_from = keep_from,
            .offset = f.offset,
        };
        l.end = end;
        l.held_len = 0;
    }
    if (self.m.tp_comm) |tc| if (tc.rank == 0) {
        try tc.sendOp(self.s, .{ .op = @backingInt(tp.Op.df_absorb), .a = @intCast(wires.len) }, std.mem.sliceAsBytes(wires));
    };
    try absorbWires(self, wires);
}

fn flushAbsorb(self: *Drafter) !void {
    const rows = self.abs_rows;
    if (rows == 0) return;
    const ps = self.pieces.items;
    try launchAddNorm(self, self.fcx, 0, self.hidden_norm, self.hctx, rows);
    var h_csegs: [num_layers * max_pieces]PrepSeg = undefined;
    for (0..self.cfg.layers) |i| {
        for (ps, 0..) |p, j| {
            h_csegs[i * ps.len + j] = .{ .k = self.ringK(p.lane, i), .v = self.ringV(p.lane, i), .begin = @intCast(p.begin), .pos = @intCast(p.pos) };
        }
    }
    try cuda.copy_source.enqueue(self.d, self.csegs, std.mem.sliceAsBytes(h_csegs[0 .. self.cfg.layers * ps.len]), self.s);
    const kvw = self.kv_heads * head_dim;
    for (0..self.cfg.layers) |i| {
        const L = &self.layers[i];
        if (rows <= 128) {
            try projectMany(self, &.{ L.k, L.v }, self.hctx, &.{ self.k_abs, self.v_abs }, rows);
        } else {
            try project(self, L.k, self.hctx, self.k_abs, rows, true);
            try project(self, L.v, self.hctx, self.v_abs, rows, true);
        }
        try packKv(self, self.k_abs, self.v_abs, rows);
        const seg_ptr = self.csegs + i * ps.len * @sizeOf(PrepSeg);
        try launchPrep(self, self.kv_pack, L.q_norm, L.k_norm, seg_ptr, ps.len, 0, rows, 0, self.kv_heads, 2 * kvw, 0, 0, kvw);
    }
    self.pieces.clearRetainingCapacity();
    self.abs_rows = 0;
}

pub fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
    const self = Drafter.cast(ptr);
    var at: usize = 0;
    while (at < items.len) {
        const batch = items[at..@min(items.len, at + max_batch)];
        try holdBatch(self, batch);
        at += batch.len;
    }
}

fn holdBatch(self: *Drafter, items: []const dr.Hold) !void {
    var ls: [max_batch]*Lane = undefined;
    var pending: [max_batch]u32 = undefined;
    var anchors: [max_batch]u64 = undefined;
    for (items, 0..) |it, j| {
        if (it.lanes != null) return error.DraftTreesUnsupported;
        if (it.depth > draft_depth) return error.DraftDepthTooLarge;
        if (it.position == 0) return error.DraftDepthTooLarge;
        ls[j] = self.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
        pending[j] = it.pending;
        anchors[j] = it.position - 1;
    }
    const S = items.len;
    const n1 = S * draft_depth;
    try runBlock(self, ls[0..S], pending[0..S], anchors[0..S]);

    var vals: [max_batch * draft_depth * 16]f32 = undefined;
    var ids: [max_batch * draft_depth * 16]u32 = undefined;
    var hid: [max_batch * draft_depth * 256]u16 = undefined;
    try self.s.synchronize();
    try self.d.check(self.d.api.cuMemcpyDtoH_v2(vals[0 .. n1 * 16].ptr, self.vals, n1 * 16 * 4), "cuMemcpyDtoH");
    try self.d.check(self.d.api.cuMemcpyDtoH_v2(ids[0 .. n1 * 16].ptr, self.top_ids, n1 * 16 * 4), "cuMemcpyDtoH");
    try self.d.check(self.d.api.cuMemcpyDtoH_v2(hid[0 .. n1 * 256].ptr, self.hid, n1 * 256 * 2), "cuMemcpyDtoH");

    for (items, ls[0..S], 0..) |it, l, j| {
        const off = j * draft_depth;
        const got = selWalk(
            self.cfg.sel_top_k,
            self.cfg.sel_rank,
            self.cfg.vocab,
            vals[off * 16 ..][0 .. draft_depth * 16],
            ids[off * 16 ..][0 .. draft_depth * 16],
            hid[off * 256 ..][0 .. draft_depth * 256],
            self.pred_cb,
            self.succ_cb,
            it.pending,
            l.held[0..it.depth],
        );
        if (got < it.depth) return error.DraftNonfinite;
        l.held_len = it.depth;
    }
}

pub fn workerBlock(self: *Drafter, wires: []const tp.BlockWire) !void {
    var ls: [max_batch]*Lane = undefined;
    var pending: [max_batch]u32 = undefined;
    var anchors: [max_batch]u64 = undefined;
    var froms: [max_batch]u64 = undefined;
    for (wires, 0..) |w, j| {
        if (w.lane_id >= self.by_id.items.len) return error.DraftStreamUnknown;
        ls[j] = self.by_id.items[w.lane_id];
        pending[j] = w.pending;
        anchors[j] = w.anchor;
        froms[j] = w.from;
    }
    const S = wires.len;
    try runBlockImpl(self, ls[0..S], pending[0..S], anchors[0..S], froms[0..S]);
}

fn runBlock(self: *Drafter, ls: []const *Lane, pending: []const u32, anchors: []const u64) !void {
    const S = ls.len;
    var froms: [max_batch]u64 = undefined;
    var wires: [max_batch]tp.BlockWire = undefined;
    for (ls, pending, anchors, 0..) |l, p, a, j| {
        froms[j] = l.from;
        wires[j] = .{ .lane_id = l.id, .pending = p, .anchor = a, .from = l.from };
    }
    if (self.m.tp_comm) |tc| if (tc.rank == 0) {
        try tc.sendOp(self.s, .{ .op = @backingInt(tp.Op.df_block), .a = @intCast(S) }, std.mem.sliceAsBytes(wires[0..S]));
    };
    try runBlockImpl(self, ls, pending, anchors, froms[0..S]);
}

fn runBlockImpl(self: *Drafter, ls: []const *Lane, pending: []const u32, anchors: []const u64, froms: []const u64) !void {
    const cfg = self.cfg;
    const S = ls.len;
    const rows = S * block;

    var h_ids: [max_batch * block]i32 = undefined;
    var h_psegs: [num_layers * max_batch]PrepSeg = undefined;
    var h_asegs: [num_layers * max_batch]AttnSeg = undefined;
    for (ls, pending, anchors, froms, 0..) |l, p, a, fr, j| {
        h_ids[j * block] = @intCast(p);
        for (1..block) |r| h_ids[j * block + r] = @intCast(cfg.mask_id);
        for (0..cfg.layers) |i| {
            h_psegs[i * S + j] = .{ .k = self.ringK(l, i), .v = self.ringV(l, i), .begin = @intCast(j * block), .pos = @intCast(a) };
            h_asegs[i * S + j] = .{ .ring = self.ringK(l, i), .anchor = @intCast(a), .from = @intCast(fr), .span = @intCast(cfg.window), .rows = @intCast(cfg.ringRows()) };
        }
    }
    try cuda.copy_source.enqueue(self.d, self.ids, std.mem.sliceAsBytes(h_ids[0..rows]), self.s);
    try cuda.copy_source.enqueue(self.d, self.psegs, std.mem.sliceAsBytes(h_psegs[0 .. cfg.layers * S]), self.s);
    try cuda.copy_source.enqueue(self.d, self.asegs, std.mem.sliceAsBytes(h_asegs[0 .. cfg.layers * S]), self.s);

    const use_graph = true;
    if (use_graph) {
        if (self.graphs[S]) |ex| {
            try ex.launchOn(self.s);
            return;
        }
        // Warm up once, then capture graph for stream count S
        try runBlockBody(self, S);
        try self.s.synchronize();
        try cuda.graph.beginCapture(self.s, .thread_local);
        runBlockBody(self, S) catch |err| {
            if (cuda.graph.endCapture(self.s)) |g| {
                var gg = g;
                gg.deinit();
            } else |_| {}
            return err;
        };
        var g = try cuda.graph.endCapture(self.s);
        defer g.deinit();
        self.graphs[S] = try g.instantiate();
        return;
    }
    try runBlockBody(self, S);
}

fn runBlockBody(self: *Drafter, S: usize) !void {
    const cfg = self.cfg;
    const rows = S * block;
    const n1 = S * draft_depth;

    // Raw un-normed target embeddings
    if (self.m.w.embed_nvfp4) |e| {
        try self.tk.embedNvfp4(self.s, self.ids, e.codes, e.scales, e.scale2, self.resid, rows, cfg.hidden);
    } else {
        try self.tk.embed.bf16(self.s, self.ids, self.m.w.embed_bf16, self.resid, rows, cfg.hidden);
    }

    const q_w = self.heads * head_dim;
    const kv_w = self.kv_heads * head_dim;
    const chunks = cfg.attnChunks();
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    const grp = self.heads / self.kv_heads;

    for (0..cfg.layers) |i| {
        const L = &self.layers[i];
        try launchAddNorm(self, self.resid, if (i > 0) self.yc else 0, L.in_norm, self.x, rows);
        try project(self, L.aconv.proj, self.x, self.dyn, rows, false);
        try launchConv(self, self.x, L.aconv.base, self.xc, rows, 0);

        try project(self, L.q, self.xc, self.q_raw, rows, false);
        try projectMany(self, &.{ L.k, L.v }, self.xc, &.{ self.k_raw, self.v_raw }, rows);
        const pseg = self.psegs + i * S * @sizeOf(PrepSeg);
        try launchPrep(self, self.q_raw, L.q_norm, L.k_norm, pseg, S, self.q_rot, rows, self.heads, 0, q_w, 0, 0, 0);
        try packKv(self, self.k_raw, self.v_raw, rows);
        try launchPrep(self, self.kv_pack, L.q_norm, L.k_norm, pseg, S, 0, rows, 0, self.kv_heads, 2 * kv_w, 0, 0, kv_w);

        // Bidirectional block + sliding context attention
        const aseg = self.asegs + i * S * @sizeOf(AttnSeg);
        {
            var a: cuda.Args = .{};
            for ([_]u64{ self.q_rot, aseg, self.pm, self.pl, self.po }) |v| a.add(v);
            a.add(int(self.kv_heads));
            a.add(int(grp));
            a.add(int(chunks));
            a.add(attn_scale);
            try cuda.launch.launch(self.dk.attn_part, .{ .grid = .{ .x = @intCast(self.kv_heads), .y = @intCast(S), .z = @intCast(chunks) }, .block = .{ .x = 256 }, .shared = attn_shared }, self.s, &a);
        }
        {
            var b: cuda.Args = .{};
            for ([_]u64{ self.pm, self.pl, self.po, self.att }) |v| b.add(v);
            b.add(int(rows));
            b.add(int(self.heads));
            b.add(int(chunks));
            try cuda.launch.launch(self.dk.attn_merge, .{ .grid = .{ .x = ceil(rows * self.heads, 8) }, .block = .{ .x = 256 } }, self.s, &b);
        }

        try project(self, L.o, self.att, self.y, rows, false);
        if (self.m.tp_comm) |tc| try tc.allReduceBf16(self.y, rows * cfg.hidden, self.s);
        try launchConv(self, self.y, L.aconv.base, self.yc, rows, 1);

        try launchAddNorm(self, self.resid, self.yc, L.post_norm, self.x, rows);
        try project(self, L.mconv.proj, self.x, self.dyn, rows, false);
        try launchConv(self, self.x, L.mconv.base, self.xc, rows, 0);

        try projectMany(self, &.{ L.gate, L.up }, self.xc, &.{ self.mg, self.mu }, rows);
        try self.tk.act.swiglu(self.s, self.mg, self.inter, self.mu, self.inter, self.act, null, rows, self.inter);
        try project(self, L.down, self.act, self.y, rows, false);
        if (self.m.tp_comm) |tc| try tc.allReduceBf16(self.y, rows * cfg.hidden, self.s);
        try launchConv(self, self.y, L.mconv.base, self.yc, rows, 1);
    }

    // Final residual add + unscaled norm (for selector) and output_multiplier-scaled norm (for target lm_head)
    try launchAddNorm(self, self.resid, self.yc, self.norm_bf16, self.x, rows);
    try self.tk.norms.rms(self.s, self.resid, .bf16, self.norm_head_f32, self.y, .bf16, rows, cfg.hidden, cfg.eps);

    // Pack the 15 draft rows (indices 1..15) of each 16-row stream block
    const h_bytes = cfg.hidden * 2;
    for (0..S) |j| {
        try self.d.check(self.d.api.cuMemcpyDtoDAsync_v2(
            self.tk_sel + j * draft_depth * h_bytes,
            self.x + (j * block + 1) * h_bytes,
            draft_depth * h_bytes,
            self.s.handle,
        ), "cuMemcpyDtoDAsync");
        try self.d.check(self.d.api.cuMemcpyDtoDAsync_v2(
            self.tk_head + j * draft_depth * h_bytes,
            self.y + (j * block + 1) * h_bytes,
            draft_depth * h_bytes,
            self.s.handle,
        ), "cuMemcpyDtoDAsync");
    }

    // Target lm_head + softcap(20.0) -> top-16 + selector hidden projection
    if (self.m.tp_comm) |tc| {
        const v_loc = self.m.w.vocab_local;
        const loc_bytes = n1 * v_loc * 2;
        try project(self, self.m.w.head, self.tk_head, self.logits_loc, n1, false);
        try tc.allGatherBytes(self.logits_loc, self.logits_gather, loc_bytes, self.s);
        if (self.rank == 0) {
            for (0..self.world) |r| {
                const cp: cuda.abi.Memcpy2D = .{
                    .src = self.logits_gather + r * loc_bytes,
                    .src_pitch = v_loc * 2,
                    .dst = self.logits + r * v_loc * 2,
                    .dst_pitch = cfg.vocab * 2,
                    .width = v_loc * 2,
                    .height = n1,
                };
                try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp, self.s.handle), "cuMemcpy2DAsync");
            }
        }
    } else {
        try project(self, self.m.w.head, self.tk_head, self.logits, n1, false);
    }
    if (self.rank == 0) {
        try self.tk.act.softcap(self.s, self.logits, self.logits, n1, cfg.vocab, self.m.w.config.final_logit_softcapping);
        {
            var a: cuda.Args = .{};
            a.add(self.logits);
            a.add(TopkArgs{ .rows = @intCast(n1), .vocab = @intCast(cfg.vocab), .k = @intCast(cfg.sel_top_k), .stride = @intCast(cfg.vocab) });
            a.add(self.vals);
            a.add(self.top_ids);
            try cuda.launch.launch(self.dk.topk16, .{ .grid = .{ .x = @intCast(n1) }, .block = .{ .x = 256 } }, self.s, &a);
        }
        try project(self, self.sel_proj, self.tk_sel, self.hid, n1, false);
    }
}

/// Warm drafter kernels and time draft block + target verify windows 1..16 on slot 0.
pub fn calibrate(self: *Drafter) !dr.Facts {
    if (self.pool.items.len == 0) try self.reserve(1);
    const l = self.pool.items[0];
    const one = [_]*Lane{l};
    const p = [_]u32{0};
    const a = [_]u64{0};
    var block_ms: f64 = 0;
    for (0..3) |run| {
        const t0 = nowNs(self.io);
        try runBlock(self, &one, &p, &a);
        try self.s.synchronize();
        if (run == 2) block_ms = msSince(self.io, t0);
    }
    try l.ring.fill8(0, self.s.handle);
    self.step_ms = block_ms / @as(f64, @floatFromInt(draft_depth));

    // Time target verify windows 1..16 on slot 0 (temporarily mapping page 0 if paged)
    const mapped = self.m.paged and self.m.caps[0] == 0;
    if (mapped) try self.m.mapPages(self.s, 0, &.{0}, 0);
    defer if (mapped) self.m.unmapPages(self.s, 0);

    const ids: [windows]u32 = @splat(0);
    for (1..windows + 1) |w| {
        var ms: [3]f64 = undefined;
        for (0..4) |run| {
            const t0 = nowNs(self.io);
            try mdl.forward(self.m, self.tk, self.s, &.{.{ .slot = 0, .p0 = 0, .tokens = ids[0..w] }}, false, 0, w);
            try self.s.synchronize();
            if (run > 0) ms[run - 1] = msSince(self.io, t0);
        }
        std.mem.sort(f64, &ms, {}, std.sort.asc(f64));
        self.costs[w - 1] = .{ .width = @intCast(w), .ms = ms[1] };
    }
    self.n_costs = windows;
    std.log.info("Muse Glimmer 1.5 DFlash-2 calibrated: verify 1..16 rows in {d:.2}..{d:.2} ms, draft block {d:.2} ms ({d:.3} ms/draft)", .{
        self.costs[0].ms, self.costs[windows - 1].ms, block_ms, self.step_ms,
    });
    return self.facts();
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn msSince(io: std.Io, t0: i96) f64 {
    return @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
}
