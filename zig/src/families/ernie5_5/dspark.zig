//! ERNIE 5.5's bundled DSpark draft on the target's model: context keys from its taps, a block through its layers.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const forward = @import("forward.zig");
const model = @import("model.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const hca = @import("hca.zig");
const hca_cuda = @import("cuda_hca.zig");
const multimax = @import("multimax.zig");
const draft_halves = @import("draft_halves.zig");
const tp = @import("tp.zig");

const DeviceBuffer = cuda.DeviceBuffer;

/// Context positions a block's rows see before it: the draft layers' window (sliding_window).
pub const window = hca.window;

/// A stream's draft context: each draft layer's keys of its last `window` positions on a ring, then a block's rows.
pub const Context = struct {
    buf: DeviceBuffer, // bf16 [layers][window + rows][head_dim]
    from: u64 = 0, // the first position it holds keys of
    end: u64 = 0, // one past the last

    pub fn init(d: *const cuda.Driver, layers: usize, rows: usize) !Context {
        return .{ .buf = try DeviceBuffer.alloc(d, layers * (window + rows) * hca.head_dim * 2) };
    }

    pub fn deinit(c: *Context) void {
        c.buf.free();
    }

    /// Positions [start, start + n) come in: a gap past the end starts it over (a kept prompt's state); none before it.
    pub fn admit(c: *Context, start: u64, n: u64) !void {
        if (start < c.end) return error.DraftContextGap;
        if (start > c.end) c.from = start;
        c.end = start + n;
        c.from = @max(c.from, c.end -| window);
    }
};

pub const Draft = struct {
    gpa: std.mem.Allocator,
    m: *model.Model,
    w: *const weights.Draft,
    /// A block's rows: the pending token, then noise tokens (dspark_block_size); the drafts are as many.
    rows: usize,
    part: u64, // the lane's split-K partials for the draft's widest call (the model's are sized for its own)
    fold_scale: u64,
    proj: u64, // bf16 [window][hidden]: absorbed rows through feature_projection, then feature_norm into mx
    mx: u64,
    kv: u64, // bf16 [window][head_dim]: a draft layer's kv of them, then kv_norm into kvn
    kvn: u64,
    tok: u64, // i32 [rows][window + rows]: every block row's keys (the context's, then the block's), counts in cnt
    cnt: u64,
    hb: forward.HcaBufs,
    ev: u64, // bf16 [rank]: the previous token's Markov row
    bias: u64, // fp32 [vocab]: its bias on the next token's logits
    picks: u64, // i32 [2][rows]: each row's draft, then its fault (1: an output not finite)
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    tok_host: []i32,
    cnt_host: []i32,
    picks_host: []i32,
    head: []u16, // bf16 [rows][hidden]: the block's head rows before the norm (for the float64 reference)
    chain: ?draft_halves.Chain = null, // two ranks: the head and picks on each rank's half of the vocabulary
    link: ?*tp.Session = null, // rank 0's: it asks the other rank for its half of each block
    halved: ?bool = null, // whether the other rank holds its half (agreed on the first block that asks)
    words: std.ArrayList(i64) = .empty,
    conf: []f32 = &.{}, // confidence_head [hidden + rank] (empty: the folder has none)
    chance: []f64 = &.{}, // each block row's: sigmoid(conf . [head row ; the previous token's w1 row])
    w1row: []u16 = &.{},
    score: bool = false, // each block also scores its rows' chances (the drafter gives them to the depth rule)

    pub fn buf(x: *Draft, len: usize) !u64 {
        return x.keep(try DeviceBuffer.alloc(x.m.d, @max(len, 4)));
    }

    /// `b` into `buffers`, which then frees it with the draft's; until the append lands, a failure frees it here.
    fn keep(x: *Draft, b: DeviceBuffer) !u64 {
        errdefer {
            var y = b;
            y.free();
        }
        try x.buffers.append(x.gpa, b);
        return b.ptr;
    }

    /// `confidence`: read the folder's confidence head for the chances (false: none read, none allocated).
    pub fn init(gpa: std.mem.Allocator, m: *model.Model, confidence: bool) !Draft {
        const c = &m.w.config;
        const w: *const weights.Draft = if (m.w.draft) |*d| d else return error.NoDraftHead;
        const rows: usize = c.dspark.block;
        if (rows == 0 or rows > m.heads() or c.hca.head_dim != hca.head_dim) return error.DraftShape;
        if (c.layers <= c.moe.dense_layers) return error.DraftShape; // the draft's MoE runs on the model's MoE rows
        const hidden: usize = c.hidden;
        const v: usize = c.vocab;
        const width = window + rows;
        const nch = (width + hca_cuda.hca.chunk - 1) / hca_cuda.hca.chunk;
        var x: Draft = .{ .gpa = gpa, .m = m, .w = w, .rows = rows, .part = 0, .fold_scale = 0, .proj = 0, .mx = 0, .kv = 0, .kvn = 0, .tok = 0, .cnt = 0, .hb = m.hb, .ev = 0, .bias = 0, .picks = 0, .tok_host = &.{}, .cnt_host = &.{}, .picks_host = &.{}, .head = &.{} };
        errdefer x.deinit();
        x.fold_scale = try x.keep(try DeviceBuffer.fromHost(m.d, std.mem.asBytes(&w.fold_scale)));
        const lane = &m.k.lane;
        var most = @max(lane.partBytes(window, w.proj), lane.partBytes(rows, m.w.head), lane.partBytes(1, w.w2));
        for (w.layers) |l| {
            const a = l.attention.hca;
            const f = l.ffn.moe;
            most = @max(most, lane.partBytes(window, a.kv));
            for ([_]cuda.qmmf.Weight{ a.q_down, a.kv, a.q_up, a.wa[0], a.gate, a.wb[0], f.router, f.fc1, f.fc2, f.s_gate, f.s_up, f.s_down[0] }) |y| most = @max(most, lane.partBytes(rows, y));
        }
        if (most > 0) x.part = try x.buf(most);
        x.proj = try x.buf(window * hidden * 2);
        x.mx = try x.buf(window * hidden * 2);
        x.kv = try x.buf(window * hca.head_dim * 2);
        x.kvn = try x.buf(window * hca.head_dim * 2);
        x.tok = try x.buf(rows * width * 4);
        x.cnt = try x.buf(rows * 4);
        const part = nch * rows * @as(usize, c.hca.heads);
        if (m.split) try @import("work_rows.zig").fullHca(&x, &x.hb, c, rows);
        x.hb.parts = .{ .po = try x.buf(part * hca.head_dim * 4), .pm = try x.buf(part * 4), .pl = try x.buf(part * 4) };
        x.ev = try x.buf(@as(usize, c.dspark.rank) * 2);
        x.bias = try x.buf(v * 4);
        x.picks = try x.buf(2 * rows * 4);
        x.tok_host = try gpa.alloc(i32, rows * width);
        x.cnt_host = try gpa.alloc(i32, rows);
        x.picks_host = try gpa.alloc(i32, 2 * rows);
        x.head = try gpa.alloc(u16, rows * hidden);
        if (confidence and w.confidence != 0) {
            const wide = hidden + c.dspark.rank;
            const raw = try gpa.alloc(u16, wide);
            defer gpa.free(raw);
            try (DeviceBuffer{ .d = m.d, .ptr = w.confidence, .len = wide * 2, .borrowed = true }).download(0, std.mem.sliceAsBytes(raw));
            x.conf = try gpa.alloc(f32, wide);
            for (x.conf, raw) |*f, h| f.* = core.bf16_round.value(h);
            x.chance = try gpa.alloc(f64, rows);
            x.w1row = try gpa.alloc(u16, c.dspark.rank);
        }
        return x;
    }

    pub fn deinit(x: *Draft) void {
        for (x.buffers.items) |*b| b.free();
        x.buffers.deinit(x.gpa);
        x.gpa.free(x.tok_host);
        x.gpa.free(x.cnt_host);
        x.gpa.free(x.picks_host);
        x.gpa.free(x.head);
        if (x.chain) |*c| c.deinit();
        x.words.deinit(x.gpa);
        x.gpa.free(x.conf);
        x.gpa.free(x.chance);
        x.gpa.free(x.w1row);
    }

    /// The context's store row base of draft layer i.
    fn store(x: *const Draft, ctx: *const Context, i: usize) u64 {
        return ctx.buf.ptr + i * (window + x.rows) * hca.head_dim * 2;
    }

    /// Target rows [start, start + n) of taps (bf16 [n][taps x hidden]) into the context: the last window's keys.
    pub fn absorb(x: *Draft, ctx: *Context, taps: u64, start: u64, n: usize) !void {
        const m = x.m;
        const c = &m.w.config;
        var k = m.kernels();
        if (x.part != 0) k.part = x.part;
        const s = m.s;
        const hidden: usize = c.hidden;
        const hd: usize = hca.head_dim;
        const eps: f32 = @floatCast(c.eps);
        if (n == 0) return;
        try ctx.admit(start, n);
        const r = @min(n, window);
        const p0 = start + n - r;
        const row = @as(usize, c.dspark.taps_n) * hidden * 2;
        try k.mm(s, taps + (n - r) * row, row / 2, r, x.w.proj, x.proj, .bf16);
        try k.norms.rms(s, x.proj, .bf16, x.w.proj_norm, x.mx, .bf16, r, hidden, eps);
        for (x.w.layers, 0..) |*l, i| {
            const a = &l.attention.hca;
            try k.mm(s, x.mx, hidden, r, a.kv, x.kv, .bf16);
            try k.norms.rms(s, x.kv, .bf16, a.kv_norm, x.kvn, .bf16, r, hd, eps);
            for (state.pieces(p0, r, window)) |pc| {
                if (pc.n == 0) continue;
                const at = x.store(ctx, i) + pc.at * hd * 2;
                try k.copy2d(s, x.kvn + pc.off * hd * 2, pc.n * hd * 2, at, pc.n * hd * 2, pc.n * hd * 2, 1);
                try k.mla.rope(s, .{ .x = at + hca.nope * 2, .x_row = hd, .x_head = 0, .out = at + hca.nope * 2, .o_row = hd, .o_head = 0 }, pc.n, 1, m.posv + (p0 + pc.off) * 4, m.inv, 1);
            }
        }
    }

    /// The block after the context through the draft layers and the head; then a draft at a time into out.
    pub fn block(x: *Draft, ctx: *const Context, pending: u32, out: []u32) !void {
        const m = x.m;
        const c = &m.w.config;
        var k = m.kernels();
        if (x.part != 0) k.part = x.part;
        const s = m.s;
        const n = x.rows;
        const hidden: usize = c.hidden;
        const hd: usize = hca.head_dim;
        const v: usize = c.vocab;
        const width = window + n;
        const eps: f32 = @floatCast(c.eps);
        if (out.len != n) return error.DraftShape;
        if (ctx.end == 0 or ctx.end + n > m.store.positions) return error.DraftContextGap;
        const q0 = ctx.end;
        // the block's embedded rows: pending, then the noise token
        for (0..n) |r| {
            const id: usize = if (r == 0) pending else c.dspark.noise_token;
            if (id >= v) return error.TokenOutOfVocab;
            try k.copy2d(s, m.w.embed + id * hidden * 2, hidden * 2, m.e + r * hidden * 2, hidden * 2, hidden * 2, 1);
        }
        const halved = try x.ask(pending);
        // every row's keys: the context's last window (ring rows), then the block's rows (non-causal)
        const seen = q0 - ctx.from;
        for (0..n) |r| {
            const t = x.tok_host[r * width ..][0..width];
            for (0..seen) |j| t[j] = @intCast((ctx.from + j) % window);
            for (0..n) |j| t[seen + j] = @intCast(window + j);
            x.cnt_host[r] = @intCast(seen + n);
        }
        try m.waiter.synchronize(s);
        try (DeviceBuffer{ .d = m.d, .ptr = x.tok, .len = n * width * 4, .borrowed = true }).upload(0, std.mem.sliceAsBytes(x.tok_host));
        try (DeviceBuffer{ .d = m.d, .ptr = x.cnt, .len = n * 4, .borrowed = true }).upload(0, std.mem.sliceAsBytes(x.cnt_host));
        const l: forward.Lists = .{ .w = width, .nch = (width + hca_cuda.hca.chunk - 1) / hca_cuda.hca.chunk };
        var cur: usize = 0;
        for (x.w.layers, 0..) |*wl, i| {
            if (i == 0) {
                try forward.mhcBroadcast(k, s, c, wl.hyper[0], m.mix, m.e, m.res[cur], m.h, n);
            } else {
                try forward.mhcPre(k, s, c, wl.hyper[0], m.mix, m.res[cur], m.h, n);
            }
            const a = &wl.attention.hca;
            var b = x.hb;
            b.store, b.pos, b.tok, b.cnt, b.freq = .{ x.store(ctx, i), m.posv + q0 * 4, x.tok, x.cnt, m.inv };
            // q's and kv's down projections and norms; the block's keys at its rows after the window's, turned
            try k.mm(s, m.h, hidden, n, a.q_down, b.qr, .bf16);
            try k.mm(s, m.h, hidden, n, a.kv, b.kv, .bf16);
            try k.norms.rms(s, b.qr, .bf16, a.q_norm, b.qrn, .bf16, n, c.hca.q_lora, eps);
            try k.norms.rms(s, b.kv, .bf16, a.kv_norm, b.kvn, .bf16, n, hd, eps);
            const keys = b.store + window * hd * 2;
            try k.copy2d(s, b.kvn, n * hd * 2, keys, n * hd * 2, n * hd * 2, 1);
            try k.mla.rope(s, .{ .x = keys + hca.nope * 2, .x_row = hd, .x_head = 0, .out = keys + hca.nope * 2, .o_row = hd, .o_head = 0 }, n, 1, b.pos, b.freq, 1);
            try forward.hcaAttend(k, s, c, a, b, m.x, n, l);
            try forward.mhcPost(k, s, m.mix, m.x, m.res[cur], m.res[1 - cur], n);
            cur = 1 - cur;
            try forward.mhcPre(k, s, c, wl.hyper[1], m.mix, m.res[cur], m.h, n);
            try forward.moeFfn(k, m.moeKernels(), s, c, &wl.ffn.moe, m.mb, m.h, m.x, n);
            try forward.mhcPost(k, s, m.mix, m.x, m.res[cur], m.res[1 - cur], n);
            cur = 1 - cur;
        }
        // the draft's fold and norm, the target's head (fp32); then each draft on the device, read back once
        try m.k.mhc.head(s, m.res[cur], x.w.fold_fnw, x.fold_scale, x.w.fold_base, m.row, .{ .rows = n }, eps, @floatCast(c.hc.eps));
        try m.k.norms.rms(s, m.row, .bf16, x.w.norm, m.rown, .bf16, n, hidden, eps);
        var picks = x.picks;
        if (halved) {
            const ch = &x.chain.?;
            try ch.lift(m);
            try ch.run(m, pending);
            picks = ch.picks;
        } else {
            try m.k.lane.matmulOut(s, m.rown, hidden, n, m.w.head, m.logits, .f32, k.part);
            const coeffs = multimax.Coeffs.fromBf16(m.w.ranges, m.w.ts);
            const rank: usize = c.dspark.rank;
            try k.copy2d(s, x.w.w1 + @as(usize, pending) * rank * 2, rank * 2, x.ev, rank * 2, rank * 2, 1);
            for (0..n) |i| {
                try m.k.lane.matmulOut(s, x.ev, rank, 1, x.w.w2, x.bias, .f32, k.part);
                try m.k.head.pick(s, .{ .logits = m.logits + i * v * 4, .bias = x.bias, .vocab = v, .k = coeffs, .w1 = x.w.w1, .rank = rank, .ev = x.ev, .out = x.picks + i * 4, .fault = x.picks + (n + i) * 4 });
            }
        }
        try m.waiter.synchronize(s);
        if (halved) try m.checkPeer();
        try (DeviceBuffer{ .d = m.d, .ptr = m.row, .len = n * hidden * 2, .borrowed = true }).download(0, std.mem.sliceAsBytes(x.head));
        try (DeviceBuffer{ .d = m.d, .ptr = picks, .len = 2 * n * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(x.picks_host));
        for (x.picks_host[n..]) |f| if (f != 0) return error.NonFiniteLogits;
        for (out, x.picks_host[0..n]) |*o, p| o.* = @intCast(p);
        if (x.score and x.conf.len > 0) try x.chances(pending, out);
    }

    /// Each block row's chance from the confidence head: its head row and the previous token's w1 row (pending first).
    fn chances(x: *Draft, pending: u32, drafts: []const u32) !void {
        const hidden: usize = x.m.w.config.hidden;
        const rank = x.w1row.len;
        for (x.chance, 0..) |*p, i| {
            const prev: usize = if (i == 0) pending else drafts[i - 1];
            try (DeviceBuffer{ .d = x.m.d, .ptr = x.w.w1 + prev * rank * 2, .len = rank * 2, .borrowed = true }).download(0, std.mem.sliceAsBytes(x.w1row));
            p.* = try chance(x.conf, x.head[i * hidden ..][0..hidden], x.w1row);
        }
    }

    /// Whether this block halves head and picks: rank 0 sends peer its pending token (agreeing once).
    fn ask(x: *Draft, pending: u32) !bool {
        if (x.chain == null or !(x.halved orelse true)) return false;
        const l = x.link orelse return true;
        try tp.encode(x.gpa, .{ .draft = .{ .pending = pending } }, &x.words);
        try l.send(x.words.items);
        if (x.halved == null) x.halved = try l.agree(x.m.s, true);
        return x.halved.?;
    }

    /// The last block's drafts replayed on the host from its head logits, a token at a time (the tests' reference).
    pub fn replay(x: *Draft, pending: u32, out: []u32) !void {
        const m = x.m;
        const c = &m.w.config;
        var k = m.kernels();
        if (x.part != 0) k.part = x.part;
        const s = m.s;
        const v: usize = c.vocab;
        const rank: usize = c.dspark.rank;
        if (out.len != x.rows) return error.DraftShape;
        const base = try x.gpa.alloc(f32, x.rows * v);
        defer x.gpa.free(base);
        const bias = try x.gpa.alloc(f32, v);
        defer x.gpa.free(bias);
        try m.waiter.synchronize(s);
        try (DeviceBuffer{ .d = m.d, .ptr = m.logits, .len = x.rows * v * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(base));
        const coeffs = multimax.Coeffs.fromBf16(m.w.ranges, m.w.ts);
        var prev: usize = pending;
        for (out, 0..) |*o, i| {
            try k.copy2d(s, x.w.w1 + prev * rank * 2, rank * 2, x.ev, rank * 2, rank * 2, 1);
            try m.k.lane.matmulOut(s, x.ev, rank, 1, x.w.w2, x.bias, .f32, k.part);
            try m.waiter.synchronize(s);
            try (DeviceBuffer{ .d = m.d, .ptr = x.bias, .len = v * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(bias));
            var best: usize = 0;
            var top = -std.math.inf(f32);
            for (base[i * v ..][0..v], bias, 0..) |z, e, j| {
                const y = multimax.apply(z + e, coeffs);
                if (!std.math.isFinite(y)) return error.NonFiniteLogits;
                if (y > top) {
                    top = y;
                    best = j;
                }
            }
            o.* = @intCast(best);
            prev = best;
        }
    }
};

/// A block row's chance from the confidence head: each BF16 product exact in f64; a non-finite input is refused.
fn chance(conf: []const f32, head: []const u16, w1row: []const u16) error{NonFiniteConfidence}!f64 {
    var z: f64 = 0;
    for (conf[0..head.len], head) |a, h| z += @as(f64, a) * @as(f64, core.bf16_round.value(h));
    for (conf[head.len..], w1row) |a, h| z += @as(f64, a) * @as(f64, core.bf16_round.value(h));
    if (!std.math.isFinite(z)) return error.NonFiniteConfidence;
    return 1 / (1 + @exp(-z));
}

test "a row's chance: BF16 products past f32's range cancel exactly, and a non-finite input is refused" {
    const conf = [_]f32{ 0x1p100, 0x1p100, 0x1p100 };
    try std.testing.expectEqual(@as(f64, 0.5), try chance(&conf, &.{ 0x7180, 0xf180 }, &.{0})); // 2^200 - 2^200
    try std.testing.expectError(error.NonFiniteConfidence, chance(&conf, &.{ 0x7f80, 0 }, &.{0})); // +inf
    try std.testing.expectError(error.NonFiniteConfidence, chance(&conf, &.{ 0, 0 }, &.{0x7fc0})); // NaN
}

test "a draft context: rows in order, a gap past its end starts it over, only the last window is held" {
    var c: Context = .{ .buf = undefined };
    try c.admit(0, 100);
    try std.testing.expectEqual([2]u64{ 0, 100 }, [2]u64{ c.from, c.end });
    try c.admit(100, 50);
    try std.testing.expectEqual([2]u64{ 150 - window, 150 }, [2]u64{ c.from, c.end });
    try std.testing.expectError(error.DraftContextGap, c.admit(149, 1));
    try c.admit(300, 7);
    try std.testing.expectEqual([2]u64{ 300, 307 }, [2]u64{ c.from, c.end });
}

test "ERNIE 5.5 Model owns a WFE waiter wired through draw, draft, and readLogits waits" {
    const Fake = struct {
        var syncs: usize = 0;
        var fail: bool = false;
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return if (fail) cuda.abi.error_not_ready else cuda.abi.success;
        }
    };
    Fake.syncs = 0;
    Fake.fail = false;
    var drv: cuda.Driver = undefined;
    drv.api.cuStreamSynchronize = Fake.sync;
    drv.write_value32 = null;
    var m: model.Model = undefined;
    m.s = .{ .d = &drv, .handle = null };
    m.waiter = .{};
    defer m.waiter.deinit();
    try m.waiter.synchronize(m.s);
    try std.testing.expectEqual(@as(usize, 1), Fake.syncs);
    try std.testing.expect(!m.waiter.refused);
    Fake.fail = true;
    try std.testing.expectError(error.NotReady, m.waiter.synchronize(m.s));
    try std.testing.expect(m.waiter.refused);
    try std.testing.expectEqual(@as(usize, 2), Fake.syncs);
}
