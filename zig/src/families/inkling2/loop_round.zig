//! Inkling 2 Mini's forward over several streams' rows: row-wise kernels once, each slot's conv and attention alone.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const plan = @import("plan.zig");
const ops = @import("ops.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const loop_math = @import("loop_math_cuda.zig");
const core = @import("core");
const engine = @import("loop_engine.zig");
const dspark = @import("dspark.zig");
const vision = @import("vision.zig");
pub const ImageRows = @import("cuda_vision.zig").ImageRows;

const Model = engine.Model;
const Kernels = engine.Kernels;
const prompt_rows = engine.prompt_rows;
const pass_rows = engine.pass_rows;
const window_rows = engine.window_rows;
const max_slots = engine.max_slots;

/// One stream's rows in a shared forward: its slot, the position of its first row, its tokens.
pub const Chain = struct { slot: usize, p0: usize, tokens: []const u32 };

const max_tiles = 128;
/// External target taps name visit slots; the last tap is the final norm rather than a visit.
fn tapChannel(visit: plan.Visit) ?usize {
    const channel = std.mem.indexOfScalar(u32, &engine.tap_layers, visit.cache_slot) orelse return null;
    return if (channel < engine.tap_layers.len - 1) channel else null;
}

/// A stream's rows of the shared scratch.
pub const Part = struct { slot: usize, p0: usize, row0: usize, n: usize };

/// Streams in one attention call: rows <= split_rows, so each global layer takes its solo (split) kernel.
pub const Group = struct {
    first: usize,
    n: usize,
    row0: usize,
    rows: usize,
    last_pos: usize,
    n_tiles: [2]usize, // sliding, global
};

/// Streams in order, a new group where the rows would pass split_rows or a stream's next piece starts.
pub fn groupsOf(parts: []const Part, out: []Group) []Group {
    var g: usize = 0;
    for (parts, 0..) |p, i| {
        const last = p.p0 + p.n - 1;
        if (g > 0 and out[g - 1].rows + p.n <= attention.split_rows and parts[i - 1].slot != p.slot) {
            out[g - 1].n += 1;
            out[g - 1].rows += p.n;
            out[g - 1].last_pos = @max(out[g - 1].last_pos, last);
            continue;
        }
        out[g] = .{ .first = i, .n = 1, .row0 = p.row0, .rows = p.n, .last_pos = last, .n_tiles = undefined };
        g += 1;
    }
    return out[0..g];
}

/// A prompt pass's (`grid`) attention calls cut on the prompt_rows grid, as passes that long made; else a stream each.
fn piecesOf(parts: []const Part, grid: bool, out: *[max_slots]Part) error{BadLoopRows}!usize {
    if (!grid) {
        @memcpy(out[0..parts.len], parts);
        return parts.len;
    }
    var n: usize = 0;
    for (parts) |p| {
        var r: usize = 0;
        while (r < p.n) : (n += 1) {
            const take = @min(p.n - r, prompt_rows - (p.p0 + r) % prompt_rows);
            if (n == out.len) return error.BadLoopRows;
            out[n] = .{ .slot = p.slot, .p0 = p.p0 + r, .row0 = p.row0 + r, .n = take };
            r += take;
        }
    }
    return n;
}

/// Every chain's rows in one pass; logits of rows [head0, head0 + heads). Each stream's bits are its solo forward's.
pub const Frame = struct { parts: [max_slots]Part, groups: [max_slots]Group, streams: usize, n_groups: usize, rows: usize, spans: [max_slots]Part, n_spans: usize };

/// Ensure every spliced image position in this chunk holds the image placeholder token.
pub fn validateImagePlaceholders(tokens: []const u32, p0: usize, spans: []const vision.Span, image_token: u32) !void {
    const hi = p0 + tokens.len;
    for (spans) |sp| {
        const cut = core.image_rows.cut(sp, p0, hi) orelse continue;
        for (tokens[cut.at - p0 ..][0..cut.n]) |tok| {
            if (tok != image_token) return error.Inkling2VisionPlacement;
        }
    }
}

/// Validate and stage live host metadata before stream capture starts.
pub fn forward(m: *Model, k: *const Kernels, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool) !void {
    const f = try prepare(m, s, chains, head0, heads, record);
    try launches(m, k, s, &f, head0, heads, record);
}

/// Prompt chunk forward with optional BF16 image row splicing after normed token embeddings.
pub fn forwardWithImages(m: *Model, k: *const Kernels, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool, images: ?ImageRows) !void {
    const im = images orelse return forward(m, k, s, chains, head0, heads, record);
    if (chains.len != 1 or record) return error.Inkling2VisionPlacement;
    try validateImagePlaceholders(chains[0].tokens, chains[0].p0, im.spans, m.w.c.image_token);
    const f = try prepare(m, s, chains, head0, heads, record);
    try launchesWithImages(m, k, s, &f, head0, heads, record, im);
}

/// Native decode/verification entry; prompt forwards retain their direct entry point.
pub fn captured(m: *Model, k: *const Kernels, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool) !void {
    const f = try prepare(m, s, chains, head0, heads, record);
    try runPrepared(m, k, s, &f, head0, heads, record);
}

pub fn runPrepared(m: *Model, k: *const Kernels, s: cuda.Stream, f: *const Frame, head0: usize, heads: usize, record: bool) !void {
    const graphs = @import("loop_graphs.zig");
    var body = Body{ .m = m, .k = k, .f = f, .head0 = head0, .heads = heads, .record = record };
    const key = graphs.keyOf(f.parts[0..f.streams], head0, heads, record, m.s.taps != 0, m.taps != 0);
    const fp = cuda.graph_cache.fingerprintOf(&.{ m.caches.ptr, m.s.ids, m.s.partial_a, m.s.taps, m.taps, @intFromPtr(k), @intFromPtr(m.w) });
    const supported = k.tfq3 == null and k.tfq5 == null;
    try m.graphs.run(m.gpa, m.d, s, if (supported) key else null, fp, .{ .ctx = &body, .run = Body.run });
}

const Body = struct {
    m: *Model,
    k: *const Kernels,
    f: *const Frame,
    head0: usize,
    heads: usize,
    record: bool,
    fn run(ctx: *anyopaque, s: cuda.Stream) anyerror!void {
        const b: *Body = @ptrCast(@alignCast(ctx));
        try launches(b.m, b.k, s, b.f, b.head0, b.heads, b.record);
    }
};

fn prepare(m: *Model, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool) !Frame {
    const c = m.w.c.text;
    if (chains.len == 0 or chains.len > max_slots) return error.BadLoopRows;
    for (chains) |ch| for (ch.tokens) |token| if (token >= c.vocab) return error.InvalidToken; // every stream, before any launch
    var parts: [max_slots]Part = undefined;
    var ids: [pass_rows]i32 = undefined;
    var pos: [pass_rows]i32 = undefined;
    var seg_of: [pass_rows]i32 = undefined;
    var segs: [max_slots]attention.Seg = undefined;
    var tiles: [max_slots * 2 * max_tiles]attention.Tile = undefined;
    var rows: usize = 0;
    for (chains, 0..) |ch, i| {
        const n = ch.tokens.len;
        if (n == 0 or ch.slot >= m.n_slots or ch.p0 + n > m.context or (record and n > window_rows)) return error.BadLoopRows;
        for (chains[0..i]) |o| if (o.slot == ch.slot) return error.BadLoopRows;
        if (rows + n > m.pass_rows or (chains.len > 1 and rows + n > engine.round_rows)) return error.BadLoopRows;
        for (ch.tokens, 0..) |token, j| {
            ids[rows + j] = @intCast(token);
            pos[rows + j] = @intCast(ch.p0 + j);
        }
        parts[i] = .{ .slot = ch.slot, .p0 = ch.p0, .row0 = rows, .n = n };
        rows += n;
    }
    // A slot's caches are `off` bf16 elements past slot 0's in Model.caches; a row's segment counts from its group.
    var pieces: [max_slots]Part = undefined;
    const n_pieces = try piecesOf(parts[0..chains.len], !record and chains.len == 1, &pieces);
    var group_buf: [max_slots]Group = undefined;
    const groups = groupsOf(pieces[0..n_pieces], &group_buf);
    for (groups, 0..) |*g, gi| {
        for (g.first..g.first + g.n) |i| {
            const p = pieces[i];
            segs[i] = .{ .row0 = @intCast(p.row0 - g.row0), .n = @intCast(p.n), .p0 = @intCast(p.p0), .off = @intCast(p.slot * m.stride() / 2) };
            @memset(seg_of[p.row0..][0..p.n], @intCast(i - g.first));
        }
        for (0..2) |kind| {
            const layer = if (kind == 0) c.local else c.global;
            const at = (gi * 2 + kind) * max_tiles;
            g.n_tiles[kind] = try attention.tiles(segs[g.first..][0..g.n], layer.q / layer.kv, tiles[at..][0..max_tiles]);
        }
    }
    if (m.taps != 0) {
        m.feature_count = chains.len;
        for (parts[0..chains.len], 0..) |part, i| m.feature_parts[i] = .{ .slot = part.slot, .p0 = part.p0, .row0 = part.row0, .n = part.n };
    }
    if (!record and heads > window_rows * chains.len) return error.BadLoopRows;
    if (head0 + heads > rows) return error.BadLoopRows;
    try m.upload(s, m.s.ids, std.mem.sliceAsBytes(ids[0..rows]));
    try m.upload(s, m.s.pos, std.mem.sliceAsBytes(pos[0..rows]));
    try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(seg_of[0..rows]));
    try m.upload(s, m.s.segs, std.mem.sliceAsBytes(segs[0..n_pieces]));
    try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles[0 .. groups.len * 2 * max_tiles]));
    if (chains.len > 1) {
        var conv: [max_slots * 6]i32 = @splat(0); // convAll's one launch: each stream's rows and slot, its history
        for (parts[0..chains.len], 0..) |p, i| {
            conv[i * 4 ..][0..4].* = .{ @intCast(p.row0), @intCast(p.n), @intCast(p.slot), 0 };
            std.mem.writeInt(u64, std.mem.asBytes(conv[max_slots * 4 + i * 2 ..][0..2]), m.slots[p.slot].hist.ptr, .little);
        }
        try m.upload(s, m.s.conv_segs, std.mem.sliceAsBytes(&conv));
    }
    const split = n_pieces > chains.len; // a split pass's row dots run a call a piece; else one call
    return .{ .parts = parts, .groups = group_buf, .streams = chains.len, .n_groups = groups.len, .rows = rows, .spans = pieces, .n_spans = if (split) n_pieces else 0 };
}

/// Only device work over staged metadata; direct execution and graphs call this same function.
pub fn launches(m: *Model, k: *const Kernels, s: cuda.Stream, f: *const Frame, head0: usize, heads: usize, record: bool) !void {
    return launchesWithImages(m, k, s, f, head0, heads, record, null);
}

fn launchesWithImages(m: *Model, k: *const Kernels, s: cuda.Stream, f: *const Frame, head0: usize, heads: usize, record: bool, images: ?ImageRows) !void {
    const c = m.w.c.text;
    const h: usize = c.hidden;
    const rows = f.rows;
    const ps = f.parts[0..f.streams];
    const groups = f.groups[0..f.n_groups];
    const all = [1]Part{.{ .slot = 0, .p0 = 0, .row0 = 0, .n = rows }};
    const spans: []const Part = if (f.n_spans > 0) f.spans[0..f.n_spans] else &all;
    const keep = m.slot;
    defer m.slot = keep;
    for (ps) |p| {
        m.recorded[p.slot] = record;
        m.slot = p.slot;
        if (record) try m.copy(s, m.slots[p.slot].backup.ptr, m.slotBase() + m.layout.at(0).conv_offset, m.layout.bytes - m.layout.at(0).conv_offset);
    }

    try ops.embed(&k.glue, s, m.s.ids, rows, m.w.embed, m.w.embed_norm, m.s.partial_a, h, c.eps);
    if (images) |im| if (im.spans.len > 0) {
        try vision.splice(m.d, s, c.hidden, im.rows, im.spans, ps[0].p0, ps[0].p0 + ps[0].n, m.s.partial_a);
    };
    var partial = m.s.partial_a;
    var next = m.s.partial_b;
    var n_blocks: usize = 0;
    const lp = c.loop.?;

    for (m.w.p.visits[0..m.w.p.n_visits], 0..) |visit, vi| {
        if (m.s.taps != 0) {
            const dk = if (k.draft) |*dk| dk else return error.DSparkKernelsMissing;
            for (dspark.taps[0 .. dspark.taps.len - 1], 0..) |tap, channel| {
                if (vi == tap) try @import("dspark_ops.zig").miniTap(dk, s, partial, m.s.taps, rows, channel, h);
            }
        }
        if (m.taps != 0) if (tapChannel(visit)) |channel| try m.captureTap(s, partial, rows, 0, channel);
        const layer = m.w.p.at(visit.layer);
        const lw = &m.w.layers[visit.layer];
        if (visit.pass >= 2 and visit.layer == lp.core_start) {
            try m.copy(s, partial, m.s.prelude, rows * h * 2);
            n_blocks = 1; // block zero is the embedding; later passes never inherit completed blocks
        }
        const messages = visit.hasMessages();
        if (messages) {
            const core_j = visit.layer - lp.core_start;
            try loop_math.messages(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm + 2 * core_j * h * 4, m.w.cross_kv + 2 * core_j * h * 4, m.s.messages, rows, 1, h, c.eps);
        }
        const nq: usize = if (layer.kind == .global) 3 else 1;
        const query = m.w.attn_queries[visit.layer];
        const blocks = m.s.blocks[0..n_blocks];
        const raw_stride = rows * h * 4;
        const norm_stride = rows * h * 2;
        if (messages) {
            // one sliding query: the roles' AR results are one, computed once into the space the mixes refill
            const once = nq == 1;
            try loop_math.ar(&k.loop, s, m.arBlocks(blocks, partial, query, if (once) m.s.normalized else m.s.raw, nq, true, rows));
            var gates: [3]loop_math.GateRole = undefined;
            var mixes: [3]ops.MixArgs = undefined;
            for (0..3) |role| {
                const ctl = lw.controllers[role];
                const state = m.s.raw + role * raw_stride;
                const zeta = m.s.zeta + role * rows * loop_math.rank * 2; // a zeta a role: the downs run at once
                gates[role] = .{ .state_f32 = if (once) m.s.normalized else state, .message_f32 = m.s.messages + role * raw_stride, .down_bf16 = ctl.down, .forget_bf16 = ctl.forget, .gain_bf16 = ctl.gain, .zeta_bf16 = zeta, .out_f32 = state };
                mixes[role] = m.mixArgs(&.{}, state, 0, @splat(lw.attn.norms[role]), m.s.normalized + role * norm_stride, 1, false, rows);
            }
            try loop_math.gateRoles(&k.loop, s, &gates, rows, loop_math.rank / 2, h, c.eps);
            try ops.mixRoles(&k.glue, s, &mixes);
        } else {
            try ops.mix(&k.glue, s, m.mixArgs(blocks, partial, query, lw.attn.norms, m.s.normalized, nq, true, rows));
        }
        const u_q = m.s.normalized;
        const u_k = if (layer.kind == .global or messages) m.s.normalized + norm_stride else u_q;
        const u_v = if (layer.kind == .global or messages) m.s.normalized + 2 * norm_stride else u_q;
        const q_width: usize = @as(usize, layer.heads.q) * layer.heads.dim;
        const kv_width: usize = @as(usize, layer.heads.kv) * layer.heads.dim;
        const rel_width: usize = @as(usize, layer.heads.q) * c.d_rel;
        const taps: usize = @as(usize, layer.heads.kv) * config.conv_taps;
        for (spans) |p| {
            const x = p.row0 * h * 2;
            try loop_math.projectQkv(&k.loop, s, u_q + x, u_k + x, u_v + x, lw.attn.wq, lw.attn.wk, lw.attn.wv, m.s.q_raw + p.row0 * q_width * 2, m.s.k_raw + p.row0 * kv_width * 2, m.s.v_raw + p.row0 * kv_width * 2, p.n, h, q_width, kv_width);
        }
        try rowdots(k, s, spans, u_q, lw.attn.wr, m.s.rel_raw, rel_width, h, true, false);
        try rowdots(k, s, spans, u_q, lw.attn.gate, m.s.gate, q_width, h, true, false);
        try rowdots(k, s, spans, u_q, lw.attn.sink, m.s.sink, layer.heads.q, h, true, false);

        const geometry = m.layerGeometry(visit.layer);
        const dynamic = layer.kind == .global;
        if (dynamic) for (0..2) |kind| {
            const dyn_out = if (kind == 0) m.s.k_dynamic else m.s.v_dynamic;
            try rowdots(k, s, spans, if (kind == 0) u_k else u_v, if (kind == 0) lw.attn.k_dynamic else lw.attn.v_dynamic, dyn_out, taps, h, false, false);
            try loop_math.roundBf16(&k.loop, s, dyn_out, dyn_out, rows * taps);
        };
        const kind_i: usize = @intFromBool(dynamic);
        const stride = attention.slotsFor(geometry, m.context);
        const part_capacity = prompt_rows * layer.heads.q * stride;
        const prep: attention.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = @floatFromInt(c.log_floor), .alpha = c.log_alpha, .eps = c.eps };
        for (0..2) |kind| try convAll(m, k, s, ps, record, visit.cache_slot, kind, .{
            .x = if (kind == 0) m.s.k_raw else m.s.v_raw,
            .state = 0,
            .w = if (kind == 0) lw.attn.k_conv else lw.attn.v_conv,
            .dyn = if (dynamic) (if (kind == 0) m.s.k_dynamic else m.s.v_dynamic) else 0,
            .out = if (kind == 0) m.s.k_conv else m.s.v_conv,
            .x_bf16 = 1,
            .heads = @intCast(layer.heads.kv),
            .c = @intCast(kv_width),
            .rows = 0,
            .mode = 0,
        }, .{ .x = kv_width * 2, .dyn = taps * 4, .out = kv_width * 2 });
        m.slot = 0; // every group's caches count from slot 0's (Seg.off)
        const cache = m.cacheOf(visit.cache_slot);
        for (groups, 0..) |g, gi| {
            const r0 = g.row0;
            const r: attention.Rows = .{
                .rows = @intCast(g.rows),
                .heads = layer.heads.q,
                .kv_heads = layer.heads.kv,
                .pos = m.s.pos + r0 * 4,
                .seg_of = m.s.seg_of + r0 * 4,
                .segs = m.s.segs + g.first * @sizeOf(attention.Seg),
                .tiles = m.s.tiles + (gi * 2 + kind_i) * max_tiles * @sizeOf(attention.Tile),
                .n_tiles = @intCast(g.n_tiles[kind_i]),
                .last_pos = @intCast(g.last_pos),
                .streams = @intCast(g.n),
            };
            const q_prepared = m.s.q_prepared + r0 * q_width * 2;
            const rel_prepared = m.s.rel_prepared + r0 * rel_width * 2;
            try attention.prep(&k.attn, s, r, geometry, prep, .{ m.s.q_raw + r0 * q_width * 2, m.s.k_conv + r0 * kv_width * 2, m.s.v_conv + r0 * kv_width * 2, m.s.rel_raw + r0 * rel_width * 2 }, .{ lw.attn.q_scale, lw.attn.rel_scale }, q_prepared, rel_prepared, cache);
            const sink = m.s.sink + r0 * layer.heads.q * 2;
            const gate = m.s.gate + r0 * q_width * 2;
            const heads_out = m.s.attn_heads + r0 * q_width * 2;
            if (attention.slides(r, geometry)) {
                try attention.slide(&k.attn, s, r, geometry, q_prepared, cache, rel_prepared, lw.attn.rel_proj, sink, gate, heads_out);
                continue;
            }
            try attention.relTable(&k.attn, s, r, rel_prepared, lw.attn.rel_proj, m.s.rel_table);
            try attention.attend(&k.attn, s, r, geometry, stride, part_capacity, q_prepared, cache, m.s.rel_table, m.s.part_o, m.s.part_ml, sink, gate, heads_out);
        }
        try rowdots(k, s, spans, m.s.attn_heads, lw.attn.wo, m.s.attn_out, h, q_width, true, false);

        if (layer.boundary) {
            try m.copy(s, m.s.blocks[n_blocks], partial, rows * h * 2);
            n_blocks += 1;
        }
        try convAll(m, k, s, ps, record, visit.cache_slot, 2, .{
            .x = m.s.attn_out,
            .state = 0,
            .w = lw.attn_conv,
            .base = if (layer.boundary) 0 else partial,
            .resid = m.s.t,
            .x_bf16 = 1,
            .c = @intCast(h),
            .rows = 0,
            .mode = 1,
        }, .{ .x = h * 2, .base = h * 2, .resid = h * 4 });

        const mlp_query = m.w.mlp_queries[visit.layer];
        const mlp_blocks = m.s.blocks[0..n_blocks];
        if (messages) {
            try loop_math.ar(&k.loop, s, m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows));
            const ctl = lw.controllers[3];
            try loop_math.gate(&k.loop, s, m.s.raw, m.s.messages + 3 * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.raw, rows, h, c.eps);
            try ops.mix(&k.glue, s, m.mixArgs(&.{}, m.s.raw, 0, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows));
        } else {
            try ops.mix(&k.glue, s, m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows));
        }
        try rowdots(k, s, spans, m.s.normalized, lw.router, m.s.route_scores, c.experts, h, false, true);
        try ops.topk(&k.glue, s, m.s.route_scores, lw.router_bias, m.s.route_pick, m.s.route_weights, rows, c.experts, c.topk, c.route_scale);
        if (lw.tfq5_experts) |tl| {
            const tk = if (k.tfq5) |*t| t else return error.Tfq5NotLoaded;
            const b = modelopt.layout(m.s.moe_scratch, rows, c.topk, h, c.expert_inter);
            try tk.moeSoftcap(s, tl, m.s.normalized, h, m.s.route_pick, c.topk, b.down, c.topk, rows, c.topk, c.gate_cap, c.up_cap, false, false);
            try modelopt.combine(&k.moe, s, m.s.route_pick, m.s.route_weights, b.down, m.s.moe_out, rows, h, c.topk, c.experts);
        } else if (lw.tfq3_experts) |tl| {
            const tk = if (k.tfq3) |*t| t else return error.Tfq3NotLoaded;
            const b = modelopt.layout(m.s.moe_scratch, rows, c.topk, h, c.expert_inter);
            try tk.moeSoftcap(s, tl, m.s.normalized, h, m.s.route_pick, c.topk, b.down, c.topk, rows, c.topk, c.gate_cap, c.up_cap, false);
            try modelopt.combine(&k.moe, s, m.s.route_pick, m.s.route_weights, b.down, m.s.moe_out, rows, h, c.topk, c.experts);
        } else {
            try modelopt.run(&k.moe, s, lw.experts, .{ .gate = c.gate_cap, .up = c.up_cap }, m.s.normalized, h, m.s.route_pick, m.s.route_weights, rows, c.topk, m.s.moe_out, m.s.moe_scratch);
        }
        try convAll(m, k, s, ps, record, visit.cache_slot, 3, .{
            .x = m.s.moe_out,
            .state = 0,
            .w = lw.mlp_conv,
            .resid = m.s.t,
            .out = next,
            .x_bf16 = 1,
            .c = @intCast(h),
            .rows = 0,
            .mode = 2,
        }, .{ .x = h * 2, .resid = h * 4, .out = h * 2 });
        std.mem.swap(u64, &partial, &next);

        if (visit.layer + 1 == lp.core_start) try m.copy(s, m.s.prelude, partial, rows * h * 2);
        if (visit.pass > 0 and visit.pass < lp.passes and visit.layer + 1 == lp.core_end) {
            try m.copy(s, m.s.bank0, m.s.blocks[n_blocks - 1], rows * h * 2);
            try m.copy(s, m.s.bank1, partial, rows * h * 2);
        }
    }

    if (heads == 0 and m.s.taps == 0 and m.taps == 0) return;
    try ops.mix(&k.glue, s, m.mixArgs(m.s.blocks[0..n_blocks], partial, m.w.output_query, .{ m.w.norm, m.w.norm, m.w.norm }, m.s.hidden, 1, true, rows));
    if (m.s.taps != 0) {
        const dk = if (k.draft) |*dk| dk else return error.DSparkKernelsMissing;
        try @import("dspark_ops.zig").miniTap(dk, s, m.s.hidden, m.s.taps, rows, dspark.taps.len - 1, h);
    }
    if (m.taps != 0) try m.captureTap(s, m.s.hidden, rows, 0, engine.tap_layers.len - 1);
    if (heads == 0) return;
    try ops.rowdot(&k.glue, s, m.s.hidden + head0 * h * 2, m.w.unembed, m.s.logits, heads, c.unpadded_vocab, h, false, false);
    try loop_math.roundBf16(&k.loop, s, m.s.logits, m.s.logits, heads * c.unpadded_vocab);
    try ops.softcap(&k.glue, s, m.s.logits, heads * c.unpadded_vocab, c.logit_cap);
}

/// Bytes a row of each of a conv's row arrays (0: the field is unused or null).
const RowBytes = struct { x: usize = 0, dyn: usize = 0, base: usize = 0, resid: usize = 0, out: usize = 0 };

/// Row dots a call a span: their tiles re-read the input rows from L2, which holds a 2048-row piece's but not a pass's.
fn rowdots(k: *const Kernels, s: cuda.Stream, spans: []const Part, x: u64, w: u64, out: u64, j: usize, c: usize, out_bf16: bool, sigmoid: bool) !void {
    const out_row = j * @as(usize, if (out_bf16) 2 else 4);
    for (spans) |p| try ops.rowdot(&k.glue, s, x + p.row0 * c * 2, w, out + p.row0 * out_row, p.n, j, c, out_bf16, sigmoid);
}

/// A conv site: one launch over every stream's rows, each on its slot (and with `record`, its history).
fn convAll(m: *Model, k: *const Kernels, s: cuda.Stream, ps: []const Part, record: bool, visit: u32, site: usize, a: ops.ConvArgs, rb: RowBytes) !void {
    if (ps.len > 1) {
        var all = a;
        m.slot = 0;
        all.state = m.convOf(visit, site);
        all.state_stride = @intCast(m.stride() / 4);
        all.segs = m.s.conv_segs;
        all.hists = if (record) m.s.conv_segs + max_slots * 16 else 0;
        all.hist = if (record) m.histOf(visit, site) - m.slots[0].hist.ptr else 0;
        for (ps) |p| all.rows = @max(all.rows, @as(i32, @intCast(p.n)));
        m.slot = ps[ps.len - 1].slot;
        return ops.conv(&k.glue, s, all, ps.len);
    }
    for (ps) |p| {
        var one = a;
        m.slot = p.slot;
        const at = struct {
            fn f(ptr: u64, bytes: usize, row0: usize) u64 {
                return if (ptr == 0) 0 else ptr + row0 * bytes;
            }
        }.f;
        one.x = at(a.x, rb.x, p.row0);
        one.dyn = at(a.dyn, rb.dyn, p.row0);
        one.base = at(a.base, rb.base, p.row0);
        one.resid = at(a.resid, rb.resid, p.row0);
        one.out = at(a.out, rb.out, p.row0);
        one.state = m.convOf(visit, site);
        one.hist = if (record) m.histOf(visit, site) else 0;
        one.rows = @intCast(p.n);
        try ops.conv(&k.glue, s, one, 1);
    }
}

test "groupsOf: streams join while their rows fit split_rows, a wider stream alone" {
    const t = std.testing;
    var buf: [max_slots]Group = undefined;
    const ps = [_]Part{
        .{ .slot = 3, .p0 = 10, .row0 = 0, .n = 1 },  .{ .slot = 0, .p0 = 99, .row0 = 1, .n = 16 },
        .{ .slot = 1, .p0 = 5, .row0 = 17, .n = 47 }, .{ .slot = 2, .p0 = 7, .row0 = 64, .n = 1 },
        .{ .slot = 4, .p0 = 0, .row0 = 65, .n = 65 },
    };
    const g = groupsOf(&ps, &buf);
    try t.expectEqual(@as(usize, 3), g.len);
    try t.expectEqual(Group{ .first = 0, .n = 3, .row0 = 0, .rows = 64, .last_pos = 114, .n_tiles = g[0].n_tiles }, g[0]);
    try t.expectEqual(Group{ .first = 3, .n = 1, .row0 = 64, .rows = 1, .last_pos = 7, .n_tiles = g[1].n_tiles }, g[1]);
    try t.expectEqual(Group{ .first = 4, .n = 1, .row0 = 65, .rows = 65, .last_pos = 64, .n_tiles = g[2].n_tiles }, g[2]);
}

test "piecesOf: a prompt pass's attention calls are the ones passes of prompt_rows make; groups never join them" {
    const t = std.testing;
    var out: [max_slots]Part = undefined;
    const pass = [_]Part{.{ .slot = 2, .p0 = 1000, .row0 = 0, .n = 7000 }};
    try t.expectEqual(@as(usize, 4), try piecesOf(&pass, true, &out));
    try t.expectEqual(Part{ .slot = 2, .p0 = 1000, .row0 = 0, .n = 1048 }, out[0]);
    try t.expectEqual(Part{ .slot = 2, .p0 = 2048, .row0 = 1048, .n = 2048 }, out[1]);
    try t.expectEqual(Part{ .slot = 2, .p0 = 6144, .row0 = 5144, .n = 1856 }, out[3]);
    const tail = [_]Part{.{ .slot = 0, .p0 = 2040, .row0 = 0, .n = 10 }};
    try t.expectEqual(@as(usize, 2), try piecesOf(&tail, true, &out));
    var buf: [max_slots]Group = undefined;
    try t.expectEqual(@as(usize, 2), groupsOf(out[0..2], &buf).len); // 8 + 2 rows: two calls, as two passes made
    try t.expectEqual(@as(usize, 1), try piecesOf(&tail, false, &out));
    try t.expectEqual(tail[0], out[0]);
}

test "DFlash2 target taps follow visit slots through repeated core layers" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var precisions: [24]plan.Precision = @splat(.nvfp4);
    const p = try plan.build(&c.text, &precisions);
    for (p.visits[0..p.n_visits]) |visit| {
        const expected: ?usize = switch (visit.cache_slot) {
            5 => 0,
            23 => 1,
            41 => 2,
            else => null,
        };
        try std.testing.expectEqual(expected, tapChannel(visit));
    }
}
