//! Ling-3.3-flash CUDA DSpark drafter (LingV3ForCausalLMDSparkMLA) for TP=1 and TP=2 RoCE.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const dc = @import("native_dspark_config.zig");
const weights = @import("weights.zig");
const dsw = @import("cuda_dspark_weights.zig");
const graph = @import("graph.zig");
const state = @import("state.zig");

const glue = graph.glue;
const ops = graph.ops;
const ds_splits: usize = 8;
const absorb_chunk: usize = 256;
const cache_width: usize = state.cache_width;
const lw: usize = 512;

/// Per-sequence DSpark KV ring and pending verify-window tap buffer.
pub const SeqState = struct {
    arena: cuda.DeviceBuffer,
    ring: [dc.max_layers]u64 = @splat(0),
    win_taps: u64 = 0,
    ring_layer_bytes: usize = 0,
    from: usize = 0,
    end: usize = 0,

    pub fn init(d: *const cuda.Driver, c: *const dc.Config) !SeqState {
        const ring_layer = @as(usize, c.ring()) * cache_width * 2;
        const win_bytes = @as(usize, state.window_rows) * c.tapWidth() * 2;
        var total: usize = 0;
        for (0..c.layers) |_| total += std.mem.alignForward(usize, ring_layer, 256);
        const win_off = total;
        total += std.mem.alignForward(usize, win_bytes, 256);
        var buf = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
        errdefer buf.free();
        try buf.fill8(0, null);
        var s: SeqState = .{ .arena = buf, .ring_layer_bytes = ring_layer };
        var off: usize = 0;
        for (0..c.layers) |li| {
            s.ring[li] = buf.ptr + off;
            off += std.mem.alignForward(usize, ring_layer, 256);
        }
        s.win_taps = buf.ptr + win_off;
        return s;
    }

    pub fn deinit(s: *SeqState) void {
        s.arena.free();
        s.* = undefined;
    }

    pub fn reset(s: *SeqState) void {
        s.from = 0;
        s.end = 0;
    }

    pub fn snapBytes(c: *const dc.Config) usize {
        return @as(usize, c.layers) * @as(usize, c.ring()) * cache_width * 2;
    }
};

/// Optional vision M-RoPE view of the current sequence.
pub const Mrope = struct {
    pos3: u64 = 0,
    frame_end: usize = 0,
    delta: i32 = 0,
    hw_n: u32 = 0,
};

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn maxPartBytes(m: *const graph.Modules, w: *const dsw.Weights, head: ?weights.Proj) usize {
    var most: usize = 16;
    const one = struct {
        fn of(mo: *const graph.Modules, p: weights.Proj, rows: usize, best: *usize) void {
            const q = switch (p) {
                .fp8g, .nvfp4, .fp8, .bf16 => |x| x,
                else => return,
            };
            for (1..rows + 1) |k| best.* = @max(best.*, mo.lane.partBytes(k, q));
        }
    };
    const B: usize = w.c.block;
    one.of(m, w.target_proj, absorb_chunk, &most);
    for (0..w.c.layers) |li| {
        const l = w.layers[li];
        one.of(m, l.kv_a, absorb_chunk, &most);
        for ([_]weights.Proj{ l.q_a, l.q_b, l.g, l.o, l.shared.gate, l.shared.up, l.shared.down }) |p| {
            one.of(m, p, B, &most);
        }
    }
    if (head) |hd| one.of(m, hd, B, &most);
    return most;
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    m: *const graph.Modules,
    stream: cuda.Stream,
    tp: ?*const cuda.tp_group.Group,
    c: dc.Config,
    w: dsw.Weights,
    arena: cuda.DeviceBuffer,
    tap_buf: u64, // bf16 [max_tap_rows][tapWidth]
    tap_slice: u64, // bf16 [absorb_chunk][tap_in_rank]
    fcx: u64, // bf16 [absorb_chunk][H]
    hctx: u64, // bf16 [absorb_chunk][H]
    kv_abs: u64, // bf16 [absorb_chunk][576]
    lat_abs: u64, // bf16 [absorb_chunk][576]
    ids: u64, // i32 [block]
    pos_dev: u64, // i32 [2]
    seq: u64, // i32 [max_block + 1]
    x: u64, // bf16 [block][H]
    normed: u64, // bf16 [block][H]
    y: u64, // bf16 [block][H]
    sh: u64, // bf16 [block][H]
    xf: u64, // bf16 [block][H]
    tmp: u64, // bf16 [block][max(H_rank*192, shared_rank, q_lora)]
    part: u64,
    qa_in: u64, // bf16 [block][q_lora]
    qr: u64, // bf16 [block][q_lora]
    q: u64, // bf16 [block][H_rank * 192]
    kv: u64, // bf16 [block][576]
    lat: u64, // bf16 [block][576]
    qa: u64, // bf16 [block][H_rank][576]
    po: u64, // fp32 [block][H_rank][ds_splits][512]
    pm: u64, // fp32 [block][H_rank][ds_splits]
    pl: u64, // fp32 [block][H_rank][ds_splits]
    ol: u64, // bf16 [block][H_rank][512]
    vn: u64, // bf16 [block][H_rank][128]
    g: u64, // bf16 [block][H_rank]
    gu: u64, // bf16 [block][2 * shared_rank]
    act: u64, // bf16 [block][shared_rank]
    xs: u64, // fp32 [block][shared_rank / 64 + 1]
    mlog: u64, // fp32 [block][experts]
    rpart: u64, // fp32 [router_ks][block][experts]
    pick: u64, // i32 [block][topk + 1]
    wts: u64, // fp32 [block][topk + 1]
    plan: cuda.grouped.Plan,
    eact: u64, // bf16 [pairs][moe_rank]
    ey: u64, // bf16 [pairs][H]
    logits_rank: u64, // bf16 [block][v_rank]
    blk_pairs: u64, // PickPair [n_vocab_blks]
    pair_local: u64, // PickPair [1] (8 bytes)
    pair_all: u64, // PickPair [2] (16 bytes)
    conf_dev: u64, // fp32 [max_block]
    xg: u64, // TP=2 gather scratch
    n_vocab_blks: usize,
    max_tap_rows: usize,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, m: *const graph.Modules, pack: *const cuda.modelopt.Packer, dir: []const u8, tc: *const config.Config, head: ?weights.Proj, group: ?*const cuda.tp_group.Group, max_tap_rows: usize) !*Drafter {
        const rank: u32 = if (group) |g| @intCast(g.rank) else 0;
        const world: u32 = if (group) |g| @intCast(g.world) else 1;
        var w = try dsw.load(gpa, io, d, stream, m, pack, dir, tc, rank, world);
        errdefer w.drop(weights.drains(stream));

        const c = &w.c;
        const H: usize = c.hidden;
        const B: usize = c.block;
        const HR: usize = w.heads_rank;
        const SR: usize = w.shared_rank;
        const MR: usize = w.moe_rank;
        const VR: usize = w.v_rank;
        const E: usize = c.experts;
        const slots: usize = c.topk + 1;
        const pairs = B * slots;
        const n_blks = (VR + 63) / 64;
        const hist = if (pairs > cuda.grouped.small) (pairs + cuda.grouped.small - 1) / cuda.grouped.small * (E + 1) else 1;
        const xg_bytes: usize = if (world > 1) @max(absorb_chunk * H * 2 * world, B * VR * 2 * world) else 16;

        const sizes = [_]usize{
            max_tap_rows * c.tapWidth() * 2, // 0 tap_buf
            absorb_chunk * w.tap_in_rank * 2, // 1 tap_slice
            absorb_chunk * H * 2, // 2 fcx
            absorb_chunk * H * 2, // 3 hctx
            absorb_chunk * cache_width * 2, // 4 kv_abs
            absorb_chunk * cache_width * 2, // 5 lat_abs
            B * 4, // 6 ids
            8, // 7 pos_dev
            (dc.max_block + 1) * 4, // 8 seq
            B * H * 2, // 9 x
            B * H * 2, // 10 normed
            B * H * 2, // 11 y
            B * H * 2, // 12 sh
            B * H * 2, // 13 xf
            B * @max(@max(HR * c.qkDim(), SR), c.q_lora) * 2, // 14 tmp
            maxPartBytes(m, &w, head), // 15 part
            B * c.q_lora * 2, // 16 qa_in
            B * c.q_lora * 2, // 17 qr
            B * HR * c.qkDim() * 2, // 18 q
            B * cache_width * 2, // 19 kv
            B * cache_width * 2, // 20 lat
            B * HR * cache_width * 2, // 21 qa
            B * HR * ds_splits * lw * 4, // 22 po
            B * HR * ds_splits * 4, // 23 pm
            B * HR * ds_splits * 4, // 24 pl
            B * HR * lw * 2, // 25 ol
            B * HR * c.v_dim * 2, // 26 vn
            B * HR * 2, // 27 g
            B * 2 * SR * 2, // 28 gu
            B * SR * 2, // 29 act
            B * (SR / 64 + 1) * 4, // 30 xs
            B * E * 4, // 31 mlog
            glue.router_ks * B * E * 4, // 32 rpart
            pairs * 4, // 33 pick
            pairs * 4, // 34 wts
            pairs * 4, // 35 plan.members
            cuda.grouped.maxItems(pairs, E + 1, 16) * 12, // 36 plan.items
            8, // 37 plan.counts
            pairs * 4, // 38 plan.rank
            hist * 4, // 39 plan.hist
            pairs * MR * 2, // 40 eact
            pairs * H * 2, // 41 ey
            B * VR * 2, // 42 logits_rank
            n_blks * 8, // 43 blk_pairs
            8, // 44 pair_local
            16, // 45 pair_all
            dc.max_block * 4, // 46 conf_dev
            xg_bytes, // 47 xg
        };
        var total: usize = 0;
        for (sizes) |sz| total += align256(@max(sz, 16));
        var arena = try cuda.DeviceBuffer.alloc(d, total);
        errdefer arena.free();
        try arena.fill8(0, null);
        var p: [sizes.len]u64 = undefined;
        var off: usize = 0;
        for (sizes, &p) |sz, *dst| {
            dst.* = arena.ptr + off;
            off += align256(@max(sz, 16));
        }

        const ds = try gpa.create(Drafter);
        ds.* = .{
            .gpa = gpa,
            .d = d,
            .m = m,
            .stream = stream,
            .tp = group,
            .c = c.*,
            .w = w,
            .arena = arena,
            .tap_buf = p[0],
            .tap_slice = p[1],
            .fcx = p[2],
            .hctx = p[3],
            .kv_abs = p[4],
            .lat_abs = p[5],
            .ids = p[6],
            .pos_dev = p[7],
            .seq = p[8],
            .x = p[9],
            .normed = p[10],
            .y = p[11],
            .sh = p[12],
            .xf = p[13],
            .tmp = p[14],
            .part = p[15],
            .qa_in = p[16],
            .qr = p[17],
            .q = p[18],
            .kv = p[19],
            .lat = p[20],
            .qa = p[21],
            .po = p[22],
            .pm = p[23],
            .pl = p[24],
            .ol = p[25],
            .vn = p[26],
            .g = p[27],
            .gu = p[28],
            .act = p[29],
            .xs = p[30],
            .mlog = p[31],
            .rpart = p[32],
            .pick = p[33],
            .wts = p[34],
            .plan = .{ .members = p[35], .items = p[36], .counts = p[37], .rank = p[38], .hist = p[39] },
            .eact = p[40],
            .ey = p[41],
            .logits_rank = p[42],
            .blk_pairs = p[43],
            .pair_local = p[44],
            .pair_all = p[45],
            .conf_dev = p[46],
            .xg = p[47],
            .n_vocab_blks = n_blks,
            .max_tap_rows = max_tap_rows,
        };
        return ds;
    }

    pub fn deinit(ds: *Drafter) void {
        ds.arena.free();
        ds.w.deinit();
        ds.gpa.destroy(ds);
    }

    fn opsOf(ds: *const Drafter, prompt: bool) graph.Ops {
        return .{ .m = ds.m, .s = ds.stream, .prompt = prompt, .part = ds.part };
    }

    fn reduce(ds: *const Drafter, o: graph.Ops, buf: u64, rows: usize) !void {
        const g = ds.tp orelse return;
        if (g.world != 2) return error.BadWorld;
        const n = rows * ds.c.hidden;
        try g.allGather(ds.stream, buf, ds.xg, n * 2);
        try o.add(ds.xg, ds.xg + n * 2, buf, n);
    }

    fn writePos(ds: *const Drafter, p0: i32) !void {
        try ds.d.check(ds.d.api.cuMemsetD32Async(ds.pos_dev, @bitCast(p0), 1, ds.stream.handle), "cuMemsetD32Async");
    }

    fn ropeAt(ds: *const Drafter, o: graph.Ops, v: ops.RopeRows, rows: usize, heads: usize, seq_pos: usize, mr: Mrope) !void {
        if (mr.pos3 != 0 and seq_pos < mr.frame_end) {
            try ds.writePos(@intCast(seq_pos));
            try o.mrope(v, rows, heads, ds.pos_dev, mr.pos3, mr.frame_end, mr.delta, mr.hw_n, ds.w.freq);
        } else {
            try ds.writePos(@intCast(@as(i64, @intCast(seq_pos)) + mr.delta));
            try ops.rope(&ds.m.ling, ds.stream, v, rows, heads, ds.pos_dev, ds.w.freq, 1);
        }
    }

    fn ringWrite(ds: *const Drafter, lat: u64, ring: u64, rows: usize, pos0: usize) !void {
        var a: cuda.Args = .{};
        a.add(lat);
        a.add(ring);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(pos0)));
        a.add(@as(c_int, @intCast(ds.c.ring())));
        try cuda.launch.launch(ds.m.dspark_kv_write, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, ds.stream, &a);
    }

    /// Absorb target hidden taps [start, start + rows) into sequence `st`'s 3-layer MLA KV ring.
    pub fn absorb(ds: *const Drafter, st: *SeqState, taps_ptr: u64, start: usize, rows: usize, mr: Mrope) !void {
        if (rows == 0) return;
        const c = &ds.c;
        const end_pos = start + rows;
        if (start > st.end or st.end == 0) st.from = start;
        const keep_from = @max(start, end_pos -| c.ring());
        if (keep_from > start) st.from = @max(st.from, keep_from);

        const H: usize = c.hidden;
        const tap_w: usize = c.tapWidth();
        const o = ds.opsOf(rows > 16);
        var off: usize = keep_from - start;
        while (off < rows) {
            const n = @min(absorb_chunk, rows - off);
            const at_pos = start + off;
            const src_row = taps_ptr + off * tap_w * 2;
            if (ds.w.world > 1) {
                try o.copy(src_row + @as(usize, ds.w.tap_in_lo) * 2, tap_w * 2, ds.tap_slice, ds.w.tap_in_rank * 2, n, @as(usize, ds.w.tap_in_rank) * 2);
                try o.mm(ds.w.target_proj, ds.tap_slice, ds.w.tap_in_rank, n, ds.fcx);
                try ds.reduce(o, ds.fcx, n);
            } else {
                try o.mm(ds.w.target_proj, src_row, tap_w, n, ds.fcx);
            }
            try glue.rmsnorm(o.set(), ds.stream, ds.fcx, H, ds.w.target_norm, ds.hctx, H, null, c.eps, n, H);

            for (0..c.layers) |li| {
                const l = ds.w.layers[li];
                try o.mm(l.kv_a, ds.hctx, H, n, ds.kv_abs);
                try glue.rmsnorm(o.set(), ds.stream, ds.kv_abs, cache_width, l.kva_norm, ds.lat_abs, cache_width, null, c.eps, n, lw);
                try ds.ropeAt(o, .{ .x = ds.kv_abs + lw * 2, .x_row = cache_width, .x_head = 0, .out = ds.lat_abs + lw * 2, .o_row = cache_width, .o_head = 0 }, n, 1, at_pos, mr);
                try ds.ringWrite(ds.lat_abs, st.ring[li], n, at_pos);
            }
            off += n;
        }
        st.end = end_pos;
    }

    /// Run 3-layer bidirectional SWA-2048 MLA+MoE block + shared lm_head + rank-256 Markov + confidence head.
    pub fn propose(ds: *const Drafter, st: *SeqState, target_embed: u64, target_head: weights.Proj, pending: u32, anchor: usize, depth: usize, out_drafts: []u32, out_confs: ?[]f32, dump_logits: ?[]u16, gather_logits: bool, mr: Mrope) !void {
        const c = &ds.c;
        if (depth == 0 or depth > c.block or out_drafts.len < depth) return error.BadDraftDepth;
        if (pending >= c.vocab) return error.BadToken;
        if (st.end != anchor) return error.DraftRowGap;

        const B: usize = c.block;
        const H: usize = c.hidden;
        const HR: usize = ds.w.heads_rank;
        const qk: usize = c.qkDim();
        const dv: usize = c.v_dim;
        const o = ds.opsOf(false);

        try ds.d.check(ds.d.api.cuMemsetD32Async(ds.ids, pending, 1, ds.stream.handle), "cuMemsetD32Async");
        if (B > 1) try ds.d.check(ds.d.api.cuMemsetD32Async(ds.ids + 4, c.mask, B - 1, ds.stream.handle), "cuMemsetD32Async");
        try ds.d.check(ds.d.api.cuMemsetD32Async(ds.seq, pending, 1, ds.stream.handle), "cuMemsetD32Async");
        try glue.embedB16(o.set(), ds.stream, ds.ids, target_embed, ds.x, B, H, 1);

        const lo: usize = @max(st.from, (anchor + 1) -| c.window);
        const hi: usize = anchor + B;
        const scale = c.smScale();
        const E: usize = c.experts;
        const top: usize = c.topk;
        const slots: usize = top + 1;
        const pairs = B * slots;
        const max_items = cuda.grouped.maxItems(pairs, E + 1, 16);

        for (0..c.layers) |li| {
            const l = ds.w.layers[li];
            try glue.rmsnorm(o.set(), ds.stream, ds.x, H, l.in_norm, ds.normed, H, null, c.eps, B, H);

            // 1. MLA projections + KV ring append + Q absorb + RoPE.
            try o.mm(l.q_a, ds.normed, H, B, ds.qa_in);
            try glue.rmsnorm(o.set(), ds.stream, ds.qa_in, c.q_lora, l.qa_norm, ds.qr, c.q_lora, null, c.eps, B, c.q_lora);
            try o.mm(l.q_b, ds.qr, c.q_lora, B, ds.q);
            try o.mm(l.kv_a, ds.normed, H, B, ds.kv);
            try glue.rmsnorm(o.set(), ds.stream, ds.kv, cache_width, l.kva_norm, ds.lat, cache_width, null, c.eps, B, lw);
            try o.mm(l.g, ds.normed, H, B, ds.g);
            try ops.absorbQ(&ds.m.ling, ds.stream, ds.q, qk, l.wk, ds.qa, cache_width, B, HR, c.qk_nope, lw);
            try ds.ropeAt(o, .{ .x = ds.q + c.qk_nope * 2, .x_row = HR * qk, .x_head = qk, .out = ds.qa + lw * 2, .o_row = HR * cache_width, .o_head = cache_width }, B, HR, anchor, mr);
            try ds.ropeAt(o, .{ .x = ds.kv + lw * 2, .x_row = cache_width, .x_head = 0, .out = ds.lat + lw * 2, .o_row = cache_width, .o_head = 0 }, B, 1, anchor, mr);
            try ds.ringWrite(ds.lat, st.ring[li], B, anchor);

            // 2. Bidirectional SWA-2048 absorbed MLA attention + split-K merge.
            {
                var a: cuda.Args = .{};
                inline for (.{ ds.qa, st.ring[li], ds.po, ds.pm, ds.pl }) |v| a.add(v);
                inline for (.{ B, HR, lo, hi, @as(usize, c.ring()), ds_splits }) |v| a.add(@as(c_int, @intCast(v)));
                a.add(scale);
                try cuda.launch.launch(ds.m.dspark_mla_attn, .{ .grid = .{ .x = @intCast(HR), .y = @intCast(ds_splits), .z = @intCast(B) }, .block = .{ .x = 256 } }, ds.stream, &a);
            }
            {
                var a: cuda.Args = .{};
                inline for (.{ ds.po, ds.pm, ds.pl, ds.ol }) |v| a.add(v);
                inline for (.{ B, HR, ds_splits }) |v| a.add(@as(c_int, @intCast(v)));
                try cuda.launch.launch(ds.m.dspark_mla_merge, .{ .grid = .{ .x = @intCast(HR), .y = @intCast(B) }, .block = .{ .x = 256 } }, ds.stream, &a);
            }
            try ops.expandV(&ds.m.ling, ds.stream, ds.ol, l.wv, ds.vn, B, HR, dv, lw);
            try o.gate(ds.vn, ds.g, HR, B, HR, dv);
            try o.mm(l.o, ds.vn, HR * dv, B, ds.y);
            try ds.reduce(o, ds.y, B);
            try o.add(ds.x, ds.y, ds.x, B * H);

            // 3. Post-attention RMSNorm + 128E top-4 BF16 MoE + shared expert.
            try glue.rmsnorm(o.set(), ds.stream, ds.x, H, l.post_norm, ds.normed, H, null, c.eps, B, H);
            try glue.router(o.set(), ds.stream, ds.normed, H, l.router, ds.mlog, ds.rpart, B, H, E);
            try ops.select(&ds.m.ling, ds.stream, ds.mlog, l.expert_bias, ds.pick, ds.wts, B, top, E, c.routed_scale, true, .{ .n = c.n_group, .keep = c.topk_group });

            try ds.m.router.route(ds.stream, ds.pick, pairs, E + 1, 16, ds.plan);
            const grp = ds.m.grouped();
            try grp.decode(ds.stream, .up, .{ .x = ds.normed, .stride = H, .slots = slots }, l.routed, ds.plan, ds.eact, max_items, pairs, 16, @intCast(E));
            try grp.decode(ds.stream, .down_bf16, .{ .x = ds.eact, .stride = ds.w.moe_rank }, l.routed, ds.plan, ds.ey, max_items, pairs, 16, @intCast(E));

            // Shared expert MLP (unclamped).
            const sr: usize = ds.w.shared_rank;
            try o.mmCols(l.shared.gate, ds.normed, H, B, ds.tmp, ds.gu, 2 * sr, 0);
            try o.mmCols(l.shared.up, ds.normed, H, B, ds.tmp, ds.gu, 2 * sr, sr);
            try ops.swiglu(&ds.m.ling, ds.stream, ds.gu, ds.act, ds.xs, 0, B, sr);
            try o.mm(l.shared.down, ds.act, sr, B, ds.sh);

            var ca: cuda.Args = .{};
            inline for (.{ ds.ey, ds.pick, ds.wts, ds.sh, ds.y, @as(i64, @intCast(B)), @as(i64, @intCast(H)), @as(c_int, @intCast(slots)), @as(c_int, @intCast(top)), @as(c_int, 0) }) |v| ca.add(v);
            try cuda.launch.launch(ds.m.combine, .{ .grid = .{ .x = @intCast(B), .y = cdiv(H, 256) }, .block = .{ .x = 256 } }, ds.stream, &ca);
            try ds.reduce(o, ds.y, B);
            try o.add(ds.x, ds.y, ds.x, B * H);
        }

        // 4. Final RMSNorm + shared target lm_head (local vocab share [B, V_rank]).
        try glue.rmsnorm(o.set(), ds.stream, ds.x, H, ds.w.final_norm, ds.xf, H, null, c.eps, B, H);
        try o.mm(target_head, ds.xf, H, B, ds.logits_rank);

        // Optional full base_logits gather/dump for oracle parity tests (symmetric across TP ranks).
        if (gather_logits or dump_logits != null) {
            const V: usize = c.vocab;
            const VR: usize = ds.w.v_rank;
            if (ds.tp) |grp| {
                try grp.allGather(ds.stream, ds.logits_rank, ds.xg, B * VR * 2);
                if (dump_logits) |out_l| {
                    if (out_l.len < B * V) return error.TooManyRows;
                    const tmp_all = try ds.gpa.alloc(u16, B * V);
                    defer ds.gpa.free(tmp_all);
                    try ds.stream.synchronize();
                    try ds.d.check(ds.d.api.cuMemcpyDtoH_v2(tmp_all.ptr, ds.xg, B * V * 2), "cuMemcpyDtoH");
                    for (0..grp.world) |r| {
                        for (0..B) |row| {
                            @memcpy(out_l[row * V + r * VR ..][0..VR], tmp_all[(r * B + row) * VR ..][0..VR]);
                        }
                    }
                }
            } else if (dump_logits) |out_l| {
                if (out_l.len < B * V) return error.TooManyRows;
                try ds.stream.synchronize();
                try ds.d.check(ds.d.api.cuMemcpyDtoH_v2(out_l.ptr, ds.logits_rank, B * V * 2), "cuMemcpyDtoH");
            }
        }

        // 5. Sequential rank-256 vanilla Markov chain (16-byte RoCE gather per step at TP=2).
        for (0..depth) |step| {
            {
                var a: cuda.Args = .{};
                inline for (.{ ds.logits_rank, ds.w.markov_w1, ds.w.markov_w2, ds.seq, ds.blk_pairs }) |v| a.add(v);
                inline for (.{ @as(usize, ds.w.v_rank), @as(usize, ds.w.v_lo), step }) |v| a.add(@as(c_int, @intCast(v)));
                try cuda.launch.launch(ds.m.dspark_markov_top1, .{ .grid = .{ .x = @intCast(ds.n_vocab_blks) }, .block = .{ .x = 256 } }, ds.stream, &a);
            }
            if (ds.tp) |grp| {
                var a1: cuda.Args = .{};
                a1.add(ds.blk_pairs);
                a1.add(@as(c_int, @intCast(ds.n_vocab_blks)));
                a1.add(ds.pair_local);
                a1.add(@as(u64, 0));
                a1.add(@as(c_int, @intCast(step)));
                try cuda.launch.launch(ds.m.dspark_pick_merge, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, ds.stream, &a1);
                try grp.allGather(ds.stream, ds.pair_local, ds.pair_all, 8);
                var a2: cuda.Args = .{};
                a2.add(ds.pair_all);
                a2.add(@as(c_int, @intCast(grp.world)));
                a2.add(@as(u64, 0));
                a2.add(ds.seq);
                a2.add(@as(c_int, @intCast(step)));
                try cuda.launch.launch(ds.m.dspark_pick_merge, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, ds.stream, &a2);
            } else {
                var a1: cuda.Args = .{};
                a1.add(ds.blk_pairs);
                a1.add(@as(c_int, @intCast(ds.n_vocab_blks)));
                a1.add(@as(u64, 0));
                a1.add(ds.seq);
                a1.add(@as(c_int, @intCast(step)));
                try cuda.launch.launch(ds.m.dspark_pick_merge, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, ds.stream, &a1);
            }
        }

        // 6. Confidence head over post-final_layernorm xf and w1[seq[s]].
        if (ds.w.has_conf) {
            var a: cuda.Args = .{};
            inline for (.{ ds.xf, ds.w.markov_w1, ds.seq, ds.w.conf_w }) |v| a.add(v);
            a.add(ds.w.conf_b);
            a.add(ds.conf_dev);
            inline for (.{ H, @as(usize, c.markov_rank), @as(usize, @intFromBool(c.conf_with_markov)), depth }) |v| a.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(ds.m.dspark_conf, .{ .grid = .{ .x = @intCast(depth) }, .block = .{ .x = 256 } }, ds.stream, &a);
        }

        try ds.stream.synchronize();
        var h_seq: [dc.max_block + 1]i32 = undefined;
        try ds.d.check(ds.d.api.cuMemcpyDtoH_v2(&h_seq, ds.seq, (depth + 1) * 4), "cuMemcpyDtoH");
        for (0..depth) |s| {
            const tok = h_seq[s + 1];
            if (tok < 0 or tok >= c.vocab) return error.BadToken;
            out_drafts[s] = @intCast(tok);
        }
        if (out_confs) |cf| {
            if (cf.len < depth) return error.BadDraftDepth;
            if (ds.w.has_conf) {
                try ds.d.check(ds.d.api.cuMemcpyDtoH_v2(cf.ptr, ds.conf_dev, depth * 4), "cuMemcpyDtoH");
            } else {
                @memset(cf[0..depth], 1.0);
            }
        }
    }
};
