//! DFlash2 drafts (--drafter): incoai/GLM-5.3-Flash-DFlash2 (Apache-2.0, read unmodified), after z-lab (MIT).
const std = @import("std");
const cuda = @import("cuda");
const mm = @import("cuda_mm.zig");
const q4 = @import("cuda_q4.zig");
const taps_mod = @import("cuda_taps.zig");
const select = @import("dflash_select.zig");
const block = @import("dflash_block.zig");
const Loop = @import("config_loop.zig").Loop;

pub const BLOCK: usize = 8;
pub const MASK: u32 = 154856;
pub const WIN: i64 = 2048; // the context window (and a ring's slots)
pub const LAYERS: usize = 5;
pub const D: usize = 4096;
pub const KVW: usize = 1024;
pub const QKV: usize = 4096 + 2 * KVW;
pub const FF: usize = 12288;
pub const RANK: usize = 256;
pub const TOPK: usize = 16;
pub const THETA: f32 = 10000;
pub const EPS: f32 = 1e-5;
pub const SCALE: f32 = 0.08838834764831845; // 128^-0.5
pub const VOCAB: usize = 154880;
pub const QH: usize = 32;
pub const HD: usize = 128;
pub const CH: usize = 16; // key chunks of the chunked attention (df_attn_part)
pub const CW: usize = 2 * TOPK; // a row's gathered ints: 16 ids, then 16 values' bits
pub const MAX_S: usize = 16; // streams one block pass drafts for
pub const MAX_M: usize = MAX_S * BLOCK; // block rows at most
pub const MAX_CTX: usize = 2048; // context rows one ingest takes (a prompt chunk's)
pub const STEP_ROWS: usize = 32; // a verify's tap rows (the shared windows' rows at most)
pub const TAP_ROW: usize = taps_mod.layers.len * D * 2; // bytes of one row's taps

/// One release's drafter sizes; the constants above are GLM-5.3-Flash's, and what is not here both share.
pub const Shape = struct {
    d: usize = D,
    kvw: usize = KVW,
    qh: usize = QH,
    hd: usize = HD,
    theta: f32 = THETA,
    scale: f32 = SCALE,
    streams: usize = 4,
    taps: [LAYERS]usize = taps_mod.layers,

    /// The fused q, k and v rows.
    pub fn qkv(s: Shape) usize {
        return s.d + 2 * s.kvw;
    }
    /// A conv's dynamic weights: two taps of two convs, one a group of 16 channels.
    pub fn dyn(s: Shape) usize {
        return 4 * s.d / 16;
    }
    /// Bytes of one row's taps.
    pub fn tapRow(s: Shape) usize {
        return s.taps.len * s.d * 2;
    }
    /// Weights in the largest linear as stored: fc, or gate and up stacked.
    pub fn largest(s: Shape, ff: usize) usize {
        return @max(s.taps.len * s.d * s.d, 2 * ff * s.d);
    }
    /// Refuses a loop these taps do not fit: one that is never run, or runs before the last gate, spoils drafts unseen.
    pub fn reached(s: Shape, l: Loop, stored: usize, held: usize) error{ DrafterCutShort, DrafterTapOutside }!void {
        if (held != stored) return error.DrafterCutShort;
        for (s.taps) |t| if (t + 1 < l.prelude + l.body * l.cycles or t >= l.runs()) return error.DrafterTapOutside;
    }
};
pub const flash: Shape = .{};
/// Inferact/GLM-5.4-DFlash2: its taps are passes over the unrolled loop, the first after the last cycle's gate.
pub const loop: Shape = .{ .d = 6144, .kvw = 768, .qh = 96, .hd = 64, .theta = 8_000_000, .scale = 0.125, .streams = 1, .taps = .{ 81, 87, 93, 99, 105 } };

/// Device bytes a stream's context ring takes (K and V of every layer; GLM-5.4's needs three quarters of it).
pub const ring_bytes: u64 = LAYERS * 2 * @as(u64, @intCast(WIN)) * KVW * 2;

/// taps_prefill's rows: a prompt pass's taps whole (TF_GLM_CHUNK_SOLO: two chunks); an ingest keeps its window's.
pub fn tapRows(prompt_rows: usize) usize {
    return @max(MAX_CTX, prompt_rows);
}

/// TF_GLM_DRAFT_CONFIDENCE: where a DFlash2 chain's chance product stops it (glm_cuda's 0.7).
pub fn confidence() !f64 {
    return @import("sys").environment.read(f64, "TF_GLM_DRAFT_CONFIDENCE", 0.7);
}

/// The drafter MLP split: two ranks as before; three or more with `wide` (Settings.draftWide) and 256-aligned shares.
pub const MlpSplit = struct { split: bool, ff: usize };
pub fn mlpSplit(world: usize, wide: bool) MlpSplit {
    if (world < 2 or (world > 2 and !wide) or FF % world != 0 or (FF / world) % 256 != 0) return .{ .split = false, .ff = FF };
    return .{ .split = true, .ff = FF / world };
}

/// Device bytes of the loader's raw scratch: a 4-bit linear's words, scales and biases, for the largest at `world`.
pub fn rawBytes(shape: Shape, bits: u8, world: usize, wide: bool) usize {
    const nk = shape.largest(mlpSplit(world, wide).ff); // the MLP width a rank holds, as dflash_load splits it
    return if (bits == 4) nk / 2 + 2 * nk / 32 + 1024 else 256;
}

/// glm_dflash's functions.
pub const Kernels = struct {
    tap: cuda.Function,
    block_qkv: cuda.Function,
    ctx_kv: cuda.Function,
    conv: cuda.Function,
    swiglu: cuda.Function,
    attn_part: cuda.Function,
    attn_merge: cuda.Function,
    sumn: cuda.Function, // the split down's fp32 partials of every rank summed in rank order
    top16_part: cuda.Function,
    top16_merge: cuda.Function,
    gsum: cuda.Function,

    pub fn load(m: cuda.Module) !Kernels {
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |n| @field(k, n) = try m.function("df_" ++ n);
        return k;
    }
};

/// A drafter linear: 4 bits (--drafter-bits 4, the default; they only propose) or bf16 tiled for glm_mm.
pub const Lin = union(enum) { q4: q4.Q4, bf16: mm.Tiled };

/// down and the selector's projection stay bf16 (their fp32 outputs are gathered or read on the host).
pub const LayerW = struct { in_norm: u64, post_norm: u64, qn: u64, kn: u64, a_base: u64, m_base: u64, qkv: Lin, kv: Lin, o: Lin, gu: Lin, down: mm.Tiled, a_proj: Lin, m_proj: Lin };

/// A stream's drafter state by slot: its ring, where its context starts, and its last verify's tap rows.
pub const Slot = struct {
    ring: ?cuda.DeviceBuffer = null,
    from: i64 = 0, // the first position the ring holds for this sequence
    v_step: u64 = 0, // the verify that wrote its rows (Drafter.verifies then)
    v_row0: usize = 0,
    v_rows: usize = 0,
    v_pos0: i64 = 0,
};

/// One stream's request: `n` rows of its last verify into its context (0: none), the anchor, rank 0's `out`, its rule.
pub const Req = struct { slot: u32, pos: i64, n: usize, anchor: u32, propose: bool = true, out: ?[]u32 = null, probs: ?[]f64 = null, sampling: ?@import("lanes").sampling.Sampling = null };

/// Context runs: `n` tap rows at `taps` (consecutive), positions pos0.., into `ring`.
pub const Run = struct { ring: u64, taps: u64, n: usize, pos0: i64 };

/// Every rank runs the ingest and the block pass on its half of the MLP and head; rank 0 selects the drafts.
pub const Drafter = struct {
    checkpoint_digest: [32]u8 = @splat(0), // the loaded artifact, for the window-price cache key
    bits: u8 = 0, // the loader's actual linear precision
    shape: Shape = flash,
    tap_row: usize = TAP_ROW, // the shape's
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    module: cuda.Module,
    k: Kernels,
    weights: cuda.DeviceBuffer,
    layers: [LAYERS]LayerW = undefined,
    fc: Lin = undefined,
    hproj: mm.Tiled = undefined,
    hnorm: u64 = 0,
    norm: u64 = 0,
    pred: []u16 = &.{}, // the selector's codebooks, bf16 [VOCAB][RANK] (host: it reads 16 rows a draft)
    succ: []u16 = &.{},
    split: bool, // the MLP split across the ranks (gate and up by rows, down by K): mlpSplit
    ff: usize, // the MLP width this rank holds
    rank: usize,
    world: usize,
    temp: f64 = 1.0, // the selector's softmax temperature for the drafts' chances
    knobs: @import("dflash_draw.zig").Knobs = .{}, // TF_GLM_DRAFT_NOISE, _EDGE, _BETA and _CUTS, read once at load
    tap_rows: usize = MAX_CTX, // taps_prefill's rows (tapRows of the engine's prompt buffers)
    scratch: cuda.DeviceBuffer = undefined,
    slots: std.ArrayList(Slot) = .empty,
    verifies: u64 = 0, // verifies so far: a slot's rows are still in taps_step while its v_step is the latest
    lost: u64 = 0, // drafts whose verify rows were gone (their context restarted)
    calls: u64 = 0,
    log: u64 = 0, // TF_GLM_DFLASH2_LOG=n: the first n rounds' drafts logged (rank 0)
    prof: ?std.Io = null, // TF_GLM_DFLASH2_PROF=1: each phase synchronized and timed, logged every 64 rounds
    phase_ms: [4]f64 = @splat(0), // ingest, tables, block pass, selector
    // device scratch (carved by dflash_load)
    x: u64 = 0,
    y: u64 = 0,
    y2: u64 = 0,
    dyn: u64 = 0,
    qkv: u64 = 0,
    q: u64 = 0,
    kb: u64 = 0,
    vb: u64 = 0,
    att: u64 = 0,
    a: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    hn: u64 = 0,
    xs: u64 = 0,
    g: u64 = 0,
    logits: u64 = 0,
    part: u64 = 0, // the linears' K-slice partials
    gs: u64 = 0, // a 4-bit linear's input group sums [MAX_CTX][5 * D / 64]
    sums: u64 = 0, // the split down's gathered fp32 partials [world][MAX_M][D]
    cin: u64 = 0,
    c1: u64 = 0,
    ctx: u64 = 0,
    ckv: u64 = 0,
    taps_step: u64 = 0,
    taps_prefill: u64 = 0,
    ids: u64 = 0,
    bpos: u64 = 0,
    rings: u64 = 0,
    starts: u64 = 0,
    froms: u64 = 0,
    cpos: u64 = 0,
    crings: u64 = 0,
    tk: u64 = 0,
    gtk: u64 = 0,
    pv: u64 = 0,
    pi: u64 = 0,
    pm: u64 = 0,
    pl: u64 = 0,
    pacc: u64 = 0,
    // host tables
    h_ids: [MAX_M]i32 = undefined,
    h_bpos: [MAX_M]i32 = undefined,
    h_rings: [MAX_S]u64 = undefined,
    h_starts: [MAX_S]i64 = undefined,
    h_froms: [MAX_S]i64 = undefined,
    h_cpos: []i64 = &.{},
    h_crings: []u64 = &.{},
    cand: []i32 = &.{}, // all ranks' gathered candidates, [world][MAX_M][CW]
    gh: []f32 = &.{}, // the selector's hidden projections [MAX_M][RANK]

    pub fn deinit(dr: *Drafter) void {
        for (dr.slots.items) |*s| if (s.ring) |*r| r.free();
        dr.slots.deinit(dr.gpa);
        dr.scratch.free();
        dr.weights.free();
        dr.module.unload();
        const g = dr.gpa;
        for ([_][]u16{ dr.pred, dr.succ }) |b| g.free(b);
        g.free(dr.h_cpos);
        g.free(dr.h_crings);
        g.free(dr.cand);
        g.free(dr.gh);
        g.destroy(dr);
    }

    /// TF_GLM_DFLASH2_PROF: the stream idle, the time since `since` added to its phase; the new mark.
    fn mark(dr: *Drafter, e: anytype, since: ?struct { i96, usize }) !i96 {
        const io = dr.prof orelse return 0;
        try e.stream.synchronize();
        const now = std.Io.Clock.awake.now(io).toNanoseconds();
        if (since) |s| dr.phase_ms[s[1]] += @as(f64, @floatFromInt(now - s[0])) / 1e6;
        return now;
    }

    /// Where a forward's taps go: a prompt chunk's rows or a verify's.
    pub fn taps(dr: *const Drafter, chunk: bool) taps_mod.Taps {
        return .{ .f = dr.k.tap, .out = if (chunk) dr.taps_prefill else dr.taps_step, .layers = &dr.shape.taps, .hidden = dr.shape.d, .streams = dr.shape.streams };
    }

    fn slot(dr: *Drafter, i: u32) !*Slot {
        if (i >= dr.slots.items.len) try dr.slots.appendNTimes(dr.gpa, .{}, i + 1 - dr.slots.items.len);
        const s = &dr.slots.items[i];
        if (s.ring == null) s.ring = try cuda.DeviceBuffer.alloc(dr.d, ring_bytes);
        return s;
    }

    pub const snapshotSlot = slot;

    /// A fresh sequence on slot `i` whose rows are tapped from position `from` (0, or a kept prompt state's).
    pub fn restart(dr: *Drafter, i: u32, from: usize) !void {
        const s = try dr.slot(i);
        s.from = @intCast(from);
        s.v_rows = 0;
    }

    /// A verify on slot `i` wrote `rows` tap rows at row `row0` of taps_step, for positions pos0...
    pub fn noteVerify(dr: *Drafter, i: u32, row0: usize, rows: usize, pos0: usize, first: bool) !void {
        if (first) dr.verifies += 1; // a shared verify's parts share one
        const s = try dr.slot(i);
        s.* = .{ .ring = s.ring, .from = s.from, .v_step = dr.verifies, .v_row0 = row0, .v_rows = rows, .v_pos0 = @intCast(pos0) };
    }

    /// A prompt chunk on slot `i` (rows start.. of a `len`-id prompt): its rows within the last window into the ring.
    pub fn prompt(dr: anytype, e: anytype, i: u32, start: usize, rows: usize, len: usize) !void {
        return dr.promptSegment(e, i, start, rows, len, 0);
    }

    /// The same ordinary context ingest, with this prompt's rows at row0 in the batched tap buffer.
    pub const promptSegment = ingestPrompt;

    /// The runs' rows through fc, the hidden norm and each layer's k, v into their rings.
    pub fn ingest(dr: *Drafter, e: anytype, runs: []const Run) !void {
        var N: usize = 0;
        for (runs) |r| N += r.n;
        if (N == 0) return;
        if (N > MAX_CTX) return error.DrafterContextTooWide;
        var row: usize = 0;
        for (runs) |r| {
            try block.copy(e, dr.cin + row * dr.tap_row, r.taps, r.n * dr.tap_row);
            for (0..r.n) |j| {
                dr.h_cpos[row + j] = r.pos0 + @as(i64, @intCast(j));
                dr.h_crings[row + j] = r.ring;
            }
            row += r.n;
        }
        try block.upload(dr, e, dr.cpos, std.mem.sliceAsBytes(dr.h_cpos[0..N]));
        try block.upload(dr, e, dr.crings, std.mem.sliceAsBytes(dr.h_crings[0..N]));
        try block.ingestPass(dr, e, N);
    }

    /// Kept rows into each context, then the block pass for every stream (every rank); rank 0 selects 7 drafts each.
    pub fn draft(dr: *Drafter, e: anytype, reqs: []const Req) !void {
        if (reqs.len == 0) return;
        if (reqs.len > MAX_S) return error.TooManyStreams;
        var tm = try dr.mark(e, null);
        var runs: [MAX_S]Run = undefined;
        var nr: usize = 0;
        for (reqs) |q| {
            const s = try dr.slot(q.slot);
            if (q.n == 0) continue;
            if (s.v_step != dr.verifies or q.n > s.v_rows or s.v_pos0 + @as(i64, @intCast(q.n)) != q.pos) {
                s.from = q.pos; // its verify rows were overwritten (or never written): its context restarts here
                dr.lost += 1;
                continue;
            }
            runs[nr] = .{ .ring = s.ring.?.ptr, .taps = dr.taps_step + s.v_row0 * dr.tap_row, .n = q.n, .pos0 = s.v_pos0 };
            nr += 1;
        }
        try dr.ingest(e, runs[0..nr]);
        tm = try dr.mark(e, .{ tm, 0 });
        var chosen: [MAX_S]Req = undefined;
        const active = @import("dflash_proposals.zig").active(reqs, &chosen);
        if (active.len == 0) return;
        const S = active.len;
        for (active, 0..) |q, i| {
            if (q.anchor >= VOCAB) return error.TokenOutsideVocabulary; // embed and codebooks read it unchecked
            const s = &dr.slots.items[q.slot];
            dr.h_rings[i] = s.ring.?.ptr;
            dr.h_starts[i] = q.pos;
            dr.h_froms[i] = s.from;
            for (0..BLOCK) |t| {
                dr.h_ids[i * BLOCK + t] = @intCast(if (t == 0) q.anchor else MASK);
                dr.h_bpos[i * BLOCK + t] = @intCast(q.pos + @as(i64, @intCast(t)));
            }
        }
        const M = S * BLOCK;
        try uploadIds(dr, e, dr.h_ids[0..M]);
        try block.upload(dr, e, dr.bpos, std.mem.sliceAsBytes(dr.h_bpos[0..M]));
        try block.upload(dr, e, dr.rings, std.mem.sliceAsBytes(dr.h_rings[0..S]));
        try block.upload(dr, e, dr.starts, std.mem.sliceAsBytes(dr.h_starts[0..S]));
        try block.upload(dr, e, dr.froms, std.mem.sliceAsBytes(dr.h_froms[0..S]));
        const rank0 = active[0].out != null;
        tm = try dr.mark(e, .{ tm, 1 });
        try block.pass(dr, e, S, rank0);
        tm = try dr.mark(e, .{ tm, 2 });
        if (rank0) {
            const words = dr.cand[0..@import("dflash_candidates.zig").Layout.init(dr.world, M, CW).read];
            const candidates = std.mem.sliceAsBytes(words);
            const hidden = std.mem.sliceAsBytes(dr.gh[0 .. M * RANK]);
            try block.downloadResults(dr, e, candidates, dr.gtk, hidden, dr.g, e.settings.dflash2_one_sync);
            if (badCandidate(words)) {
                try block.download(dr, e, candidates, dr.gtk);
                if (badCandidate(words)) return error.InvalidDraftCandidate;
            }
            for (active, 0..) |q, i| select.select(dr, i, M, q);
            if (dr.log > dr.calls) for (active) |q| std.log.info("dflash2 round {d}: slot {d} pos {d} kept {d} anchor {d} drafts {any}", .{ dr.calls, q.slot, q.pos, q.n, q.anchor, q.out.?[0 .. BLOCK - 1] });
            if (dr.calls % 256 == 255) std.log.info("dflash2: {d} rounds, {d} contexts restarted", .{ dr.calls + 1, dr.lost });
        }
        _ = try dr.mark(e, .{ tm, 3 });
        dr.calls += 1;
        if (dr.prof != null and dr.calls % 64 == 0) {
            const k: f64 = 64;
            std.log.info("dflash2 ms a round: ingest {d:.2} tables {d:.2} block {d:.2} select {d:.2}", .{ dr.phase_ms[0] / k, dr.phase_ms[1] / k, dr.phase_ms[2] / k, dr.phase_ms[3] / k });
            dr.phase_ms = @splat(0);
        }
    }
};

// Check the rows select reads, excluding anchors, score bits and df_top16's no-winner sentinel.
fn badCandidate(words: []const i32) bool {
    for (0..words.len / CW) |row| {
        if (row % BLOCK == 0) continue;
        for (words[row * CW ..][0..TOPK]) |id| {
            if (id != std.math.maxInt(i32) and (id < 0 or id >= VOCAB)) return true;
        }
    }
    return false;
}

fn uploadIds(dr: *const Drafter, e: anytype, ids: []const i32) !void {
    try @import("cuda_forward.zig").checkTokenIds(ids, e.c.vocab);
    try block.upload(dr, e, dr.ids, std.mem.sliceAsBytes(ids));
}

/// Prompt context kept in the window; row0 is a tap-buffer offset, not a position; tap_row is a row's bytes.
pub fn promptRun(ring: u64, taps: u64, start: usize, rows: usize, len: usize, row0: usize, cap: usize, tap_row: usize) !?Run {
    if (start > len or rows > len - start) return error.BadPromptContext;
    if (rows > cap or row0 > cap - rows) return error.DrafterContextTooWide;
    const keep_from = len -| @as(usize, @intCast(WIN));
    if (start + rows <= keep_from) return null;
    const lo = keep_from -| start;
    return .{ .ring = ring, .taps = taps + (row0 + lo) * tap_row, .n = rows - lo, .pos0 = @intCast(start + lo) };
}

pub fn ingestPrompt(dr: anytype, e: anytype, i: u32, start: usize, rows: usize, len: usize, row0: usize) !void {
    const s = try dr.slot(i);
    const run = (try promptRun(s.ring.?.ptr, dr.taps_prefill, start, rows, len, row0, dr.tap_rows, dr.tap_row)) orelse return;
    try dr.ingest(e, &.{run});
}

test "GLM-5.4 drafter: only the release's loop, whole, is one its taps fit" {
    const l: Loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    try loop.reached(l, 78, 78);
    for ([_]usize{ 77, 54, 26, 1 }) |held| try std.testing.expectError(error.DrafterCutShort, loop.reached(l, 78, held));
    const others = [_]Loop{
        .{ .prelude = 25, .body = 28, .coda = 24 }, // the last tap is past the last run
        .{ .prelude = 27, .body = 28, .coda = 23 }, // the first tap is before the last gate
        .{ .prelude = 26, .body = 28, .coda = 24, .cycles = 1 },
        .{ .prelude = 26, .body = 28, .coda = 24, .cycles = 3 },
    };
    for (others) |o| try std.testing.expectError(error.DrafterTapOutside, loop.reached(o, 78, 78));
}

test "GLM embedding: DFlash generated IDs are checked before their upload" {
    const Fake = struct {
        var calls: usize = 0;
        fn copy(_: u64, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            calls += 1;
            return cuda.abi.error_not_ready;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemcpyHtoDAsync_v2 = Fake.copy;
    var dr: Drafter = undefined;
    dr.ids = 0;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const e = .{ .d = &d, .stream = stream, .c = @import("config.zig").Config{ .vocab = 154880 } };
    for ([_][2]i32{ .{ 154880, MASK }, .{ -1, MASK }, .{ 0, 154880 }, .{ MASK, -1 } }) |ids| {
        try std.testing.expectError(error.BadTokenId, uploadIds(&dr, &e, &ids));
        try std.testing.expectEqual(0, Fake.calls);
    }
    try std.testing.expectError(error.NotReady, uploadIds(&dr, &e, &.{ 127, MASK }));
    try std.testing.expect(Fake.calls > 0);
}
