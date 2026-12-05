//! Inkling 2 Mini's per-stream state and prompt snapshots on one HIP rank: loop_engine.zig's Model without the forward.
const std = @import("std");
const hip = @import("hip");
const family = @import("inkling2_family");
const config = family.config;
const loop = family.loop;
const attention = @import("inkling2_hip");
const hip_weights = family.hip_weights;
const snapshot = @import("hip_snapshot.zig");

pub const Weights = hip_weights.Weights;
pub const prompt_rows: usize = 2048;
pub const window_rows: usize = 16;
/// A shared forward's rows at most: several streams' windows in one pass (loop_round.zig).
pub const round_rows: usize = 128;
pub const max_slots = 16;

/// conv.hip's RewindSite (ops.cu's on CUDA): a site's state address, its rows' byte offsets in hist and backup.
pub const RewindSite = extern struct { state: u64, hist: i64, backup: i64, c: i32, pad: i32 = 0 };

/// The forward's buffers every stream shares, one device address each (loop_engine.zig's Scratch).
pub const Scratch = struct {
    ids: u64 = 0,
    pos: u64 = 0,
    seg_of: u64 = 0,
    segs: u64 = 0,
    tiles: u64 = 0,
    blocks: [config.max_blocks]u64 = @splat(0),
    partial_a: u64 = 0,
    partial_b: u64 = 0,
    prelude: u64 = 0,
    bank0: u64 = 0,
    bank1: u64 = 0,
    raw: u64 = 0, // three FP32 AR/gate rows per token
    zeta: u64 = 0, // a gate's bottleneck values per token, between its down and up halves
    messages: u64 = 0, // four FP32 message rows per token
    normalized: u64 = 0, // three BF16 rows per token
    t: u64 = 0,
    q_raw: u64 = 0,
    rel_raw: u64 = 0,
    sink: u64 = 0,
    gate: u64 = 0,
    k_raw: u64 = 0,
    v_raw: u64 = 0,
    k_conv: u64 = 0,
    v_conv: u64 = 0,
    k_dynamic: u64 = 0,
    v_dynamic: u64 = 0,
    q_prepared: u64 = 0,
    rel_prepared: u64 = 0,
    rel_table: u64 = 0,
    part_o: u64 = 0,
    part_ml: u64 = 0,
    attn_heads: u64 = 0,
    attn_out: u64 = 0,
    route_scores: u64 = 0,
    route_pick: u64 = 0,
    route_weights: u64 = 0,
    moe_out: u64 = 0,
    moe_act: u64 = 0, // each route's activations, [rows * topk][expert_inter] bf16
    moe_down: u64 = 0, // each route's down rows, [rows * topk][hidden] bf16
    hidden: u64 = 0,
    logits: u64 = 0,
};

/// Each scratch buffer's bytes at `context`, sized as on CUDA with hip_attention.zig's partials.
pub fn scratchSizes(c: *const config.Text, context: usize) Scratch {
    const rows = prompt_rows;
    const h: u64 = c.hidden;
    const q: u64 = @as(u64, c.global.q) * c.global.dim;
    const kv: u64 = @as(u64, c.local.kv) * c.local.dim;
    const rank: u64 = if (c.loop) |lp| lp.gate_rank else 0;
    const local = attention.Layer.sliding(c.window, @intCast(@min(prompt_rows, context)));
    const global = attention.Layer.global(@intCast(context));
    const part_slots = @max(rows * c.local.q * attention.slotsFor(local, context), rows * c.global.q * attention.slotsFor(global, context));
    return .{
        .ids = rows * 4,
        .pos = rows * 4,
        .seg_of = rows * 4,
        .segs = max_slots * @sizeOf(attention.Seg),
        .tiles = max_slots * 2 * 128 * @sizeOf(attention.Tile),
        .blocks = @splat(rows * h * 2),
        .partial_a = rows * h * 2,
        .partial_b = rows * h * 2,
        .prelude = rows * h * 2,
        .bank0 = rows * h * 2,
        .bank1 = rows * h * 2,
        .raw = 3 * rows * h * 4,
        .zeta = rows * rank * 2,
        .messages = 4 * rows * h * 4,
        .normalized = 3 * rows * h * 2,
        .t = rows * h * 4,
        .q_raw = rows * q * 2,
        .rel_raw = rows * c.global.q * c.d_rel * 2,
        .sink = rows * c.global.q * 2,
        .gate = rows * q * 2,
        .k_raw = rows * kv * 2,
        .v_raw = rows * kv * 2,
        .k_conv = rows * kv * 2,
        .v_conv = rows * kv * 2,
        .k_dynamic = rows * c.global.kv * config.conv_taps * 4,
        .v_dynamic = rows * c.global.kv * config.conv_taps * 4,
        .q_prepared = rows * q * 2,
        .rel_prepared = rows * c.global.q * c.d_rel * 2,
        .rel_table = attention.tableBytes(rows, c.global.q),
        .part_o = part_slots * attention.head_dim * 4,
        .part_ml = part_slots * 8,
        .attn_heads = rows * q * 2,
        .attn_out = rows * h * 2,
        .route_scores = rows * c.experts * 4,
        .route_pick = rows * c.experts * 4,
        .route_weights = rows * c.experts * 4,
        .moe_out = rows * h * 2,
        .moe_act = rows * c.topk * @as(u64, c.expert_inter) * 2,
        .moe_down = rows * c.topk * h * 2,
        .hidden = rows * h * 2,
        .logits = round_rows * @as(u64, c.unpadded_vocab) * 4,
    };
}

/// The device bytes the scratch takes: each buffer at least 256 bytes, as `Model.alloc` asks.
pub fn scratchBytes(c: *const config.Text, context: usize) u64 {
    const sizes = scratchSizes(c, context);
    var n: u64 = 0;
    inline for (@typeInfo(Scratch).@"struct".field_names) |f| {
        if (@FieldType(Scratch, f) == u64) {
            n += @max(@field(sizes, f), 256);
        } else for (@field(sizes, f)) |x| {
            n += @max(x, 256);
        }
    }
    return n;
}

/// A stream's state: every visit's K/V rows and conv states, its rewind sites, window backup and history, last logits.
pub const Slot = struct { cache: hip.DeviceBuffer, sites: hip.DeviceBuffer, backup: hip.DeviceBuffer, hist: hip.DeviceBuffer, last: hip.DeviceBuffer };

/// A slot's sizes: cache layout, four rewind sites a visit, window backup and history, last prompt row's FP32 logits.
pub fn slotAllocs(layout: *const loop.CacheLayout, c: *const config.Text, visits: usize) [5]usize {
    const kv: usize = @as(usize, c.local.kv) * c.local.dim;
    return .{
        @intCast(layout.bytes),
        visits * 4 * @sizeOf(RewindSite),
        @intCast(layout.bytes - layout.at(0).conv_offset),
        visits * (2 * kv + 2 * c.hidden) * window_rows * 4,
        @as(usize, c.unpadded_vocab) * 4,
    };
}

/// The device bytes each served stream holds: its slot's five allocations.
pub fn streamBytes(m: *const Model) u64 {
    var n: u64 = 0;
    for (slotAllocs(&m.layout, &m.w.c.text, m.w.p.n_visits)) |x| n += x;
    return n;
}

/// What this state refuses before any allocation: an unlooped config, other gates or KV widths, a context out of range.
pub fn admit(c: *const config.Config, context: usize) !void {
    try loop.validateLoad(c, 1, false);
    // loop.CacheLayout sizes every visit's k and v conv states by the sliding layers' key/value width
    if (c.text.global.kv * c.text.global.dim != c.text.local.kv * c.text.local.dim) return error.UnsupportedInkling2KvWidths;
    if (context == 0 or context > c.text.max_context) return error.Inkling2ContextOutOfRange;
}

/// The serve log's line for a refusal this file names, null for any other error.
pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Inkling2ContextOutOfRange => "inkling2_loop: --context must be at least 1 and at most config.json's text_config.model_max_length; serve with a --context in that range",
        error.Inkling2LoopRequired => "inkling2_loop: the HIP engine serves looped checkpoints only (text_config.loop_config); this config has no loop",
        error.UnsupportedLoopGateRank => "inkling2_loop: the loop's gates have rank 64 (loop_config.gate_rank); this config names another",
        error.UnsupportedInkling2KvWidths => "inkling2_loop: every visit's k and v convolutions take the sliding layers' key/value width; this config's global layers have another",
        error.Inkling2TooManyStreams => "inkling2_loop: the HIP engine holds at most 16 streams; lower --parallel",
        error.StateOfAnotherModel => "inkling2_loop: a saved prompt state belongs to another model and was not restored",
        error.BadLoopSnapshot => "inkling2_loop: a saved prompt state does not fit this stream's context or size and was not restored",
        error.NotAtMark => "inkling2_loop: a prompt state is saved only at a position from 1 to the stream's context",
        else => null,
    };
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    r: *const hip.Runtime,
    w: *const Weights,
    context: usize,
    layout: loop.CacheLayout,
    slots: [max_slots]Slot = undefined,
    n_slots: usize = 0,
    slot: usize = 0, // the slot snapshots and resets use; forwards share the scratch
    s: Scratch = .{},
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,

    /// Refuses what `admit` refuses, then allocates the scratch and the first stream's slot.
    pub fn init(gpa: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, w: *const Weights, context: usize) !Model {
        try admit(&w.c, context);
        const layout = try loop.CacheLayout.init(&w.c.text, &w.p, @intCast(context));
        var m: Model = .{ .gpa = gpa, .r = r, .w = w, .context = context, .layout = layout };
        errdefer m.deinit();
        const sizes = scratchSizes(&w.c.text, context);
        inline for (@typeInfo(Scratch).@"struct".field_names) |f| {
            if (@FieldType(Scratch, f) == u64) {
                @field(m.s, f) = try m.alloc(@field(sizes, f));
            } else for (&@field(m.s, f), @field(sizes, f)) |*at, n| at.* = try m.alloc(n);
        }
        try m.addSlots(s, 1);
        return m;
    }

    pub fn deinit(m: *Model) void {
        for (m.buffers.items) |*b| b.free();
        m.buffers.deinit(m.gpa);
        for (m.slots[0..m.n_slots]) |*slot| freeSlot(slot);
        m.* = undefined;
    }

    fn alloc(m: *Model, bytes: u64) !u64 {
        try m.buffers.ensureUnusedCapacity(m.gpa, 1);
        const b = try hip.DeviceBuffer.alloc(m.r, @intCast(@max(bytes, 256)));
        m.buffers.appendAssumeCapacity(b);
        return b.base();
    }

    fn freeSlot(slot: *Slot) void {
        for ([5]*hip.DeviceBuffer{ &slot.last, &slot.hist, &slot.backup, &slot.sites, &slot.cache }) |b| b.free();
    }

    /// A slot's five allocations, sized by slotAllocs.
    pub fn newSlot(m: *const Model) !Slot {
        const sizes = slotAllocs(&m.layout, &m.w.c.text, m.w.p.n_visits);
        var cache = try hip.DeviceBuffer.alloc(m.r, sizes[0]);
        errdefer cache.free();
        var sites = try hip.DeviceBuffer.alloc(m.r, sizes[1]);
        errdefer sites.free();
        var backup = try hip.DeviceBuffer.alloc(m.r, sizes[2]);
        errdefer backup.free();
        var hist = try hip.DeviceBuffer.alloc(m.r, sizes[3]);
        errdefer hist.free();
        const last = try hip.DeviceBuffer.alloc(m.r, sizes[4]);
        return .{ .cache = cache, .sites = sites, .backup = backup, .hist = hist, .last = last };
    }

    /// Allocates slots until `n` exist, each with its own rewind sites and zeroed conv states.
    pub fn addSlots(m: *Model, s: hip.Stream, n: usize) !void {
        if (n > max_slots) return error.Inkling2TooManyStreams;
        const keep = m.slot;
        defer m.slot = keep;
        var sites: [config.max_visits * 4]RewindSite = undefined;
        while (m.n_slots < n) {
            var slot = try m.newSlot();
            errdefer freeSlot(&slot);
            m.slots[m.n_slots] = slot;
            m.slot = m.n_slots;
            const table = m.siteTable(&sites);
            try slot.sites.upload(0, std.mem.sliceAsBytes(table));
            try m.reset(s);
            try s.synchronize();
            m.n_slots += 1;
        }
    }

    /// The current slot's rewind sites, four a visit: k, v, the attention residual's and the MLP's conv states.
    fn siteTable(m: *const Model, out: []RewindSite) []RewindSite {
        const c = m.w.c.text;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const conv0 = m.slotBase() + m.layout.at(0).conv_offset;
        const hist0 = m.slots[m.slot].hist.base();
        for (0..m.w.p.n_visits) |v| for (0..4) |site| {
            const state = m.convOf(@intCast(v), site);
            out[v * 4 + site] = .{
                .state = state,
                .hist = @intCast(m.histOf(@intCast(v), site) - hist0),
                .backup = @intCast(state - conv0),
                .c = @intCast(if (site < 2) kv else c.hidden),
            };
        };
        return out[0 .. m.w.p.n_visits * 4];
    }

    pub fn slotBase(m: *const Model) u64 {
        return m.slots[m.slot].cache.base();
    }

    /// A visit's K and V rings in the current slot, as hip_attention's launches take them.
    pub fn cacheOf(m: *const Model, visit: u32) attention.Cache {
        const slot = m.layout.at(visit);
        const base = m.slotBase() + slot.kv_offset;
        return .{ .k = base, .v = base + slot.kv_bytes / 2 };
    }

    fn widths(m: *const Model) [4]usize {
        const c = m.w.c.text;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        return .{ kv, kv, c.hidden, c.hidden };
    }

    /// A visit's conv state `site` in the current slot: three FP32 rows of its width.
    pub fn convOf(m: *const Model, visit: u32, site: usize) u64 {
        const w = m.widths();
        var at = m.slotBase() + m.layout.at(visit).conv_offset;
        for (0..site) |i| at += 3 * w[i] * 4;
        return at;
    }

    /// A visit's history rows of conv `site` in the current slot: a window's FP32 inputs of its width.
    pub fn histOf(m: *const Model, visit: u32, site: usize) u64 {
        const w = m.widths();
        var at = m.slots[m.slot].hist.base() + visit * window_rows * (w[0] + w[1] + w[2] + w[3]) * 4;
        for (0..site) |i| at += window_rows * w[i] * 4;
        return at;
    }

    fn copy(m: *const Model, s: hip.Stream, dst: u64, src: u64, n: usize) !void {
        try hip.runtime.check(m.r.api.hipMemcpyDtoDAsync(@ptrFromInt(dst), @ptrFromInt(src), n, s.handle));
    }

    /// Zeroes the current slot's conv states; its K/V rows are read only at positions a forward wrote.
    pub fn reset(m: *const Model, s: hip.Stream) !void {
        const conv = m.layout.at(0).conv_offset;
        try hip.runtime.check(m.r.api.hipMemsetAsync(@ptrFromInt(m.slotBase() + conv), 0, @intCast(m.layout.bytes - conv), s.handle));
    }

    pub const Saved = struct {
        at: u32,
        visits: u32,
        passes: u32,
        hidden: u32,
        buf: hip.DeviceBuffer,
    };

    /// Compact bytes for all kept K/V rows and every conv state of all visits (hip_snapshot.zig).
    pub fn snapshotBytes(m: *const Model, at: usize) u64 {
        return snapshot.bytes(&m.w.c.text, &m.w.p, &m.layout, at);
    }

    /// Each piece of hip_snapshot's walk as one device copy on `s`, out to the snapshot or back into the slot.
    const Copies = struct {
        m: *const Model,
        s: hip.Stream,
        slot: u64,
        saved: u64,
        out: bool,

        pub fn piece(x: *const Copies, p: snapshot.Piece) !void {
            const dev = x.slot + p.slot;
            const buf = x.saved + p.saved;
            try x.m.copy(x.s, if (x.out) buf else dev, if (x.out) dev else buf, @intCast(p.len));
        }
    };

    fn copyState(m: *const Model, s: hip.Stream, saved: *const Saved, out: bool) !void {
        const copies: Copies = .{ .m = m, .s = s, .slot = m.slotBase(), .saved = saved.buf.base(), .out = out };
        _ = try snapshot.walk(&m.w.c.text, &m.w.p, &m.layout, saved.at, &copies);
    }

    /// The current slot's state at `at` into a new device buffer, queued on `s`.
    pub fn save(m: *const Model, s: hip.Stream, at: u32) !*Saved {
        if (at == 0 or at > m.context) return error.NotAtMark;
        const saved = try m.gpa.create(Saved);
        errdefer m.gpa.destroy(saved);
        const lp = m.w.c.text.loop.?;
        saved.* = .{ .at = at, .visits = m.w.p.n_visits, .passes = lp.passes, .hidden = m.w.c.text.hidden, .buf = try hip.DeviceBuffer.alloc(m.r, @intCast(@max(m.snapshotBytes(at), 256))) };
        errdefer {
            s.synchronize() catch {}; // copies already queued may still write the buffer
            saved.buf.free();
        }
        try m.copyState(s, saved, true);
        return saved;
    }

    /// `saved` into the current slot, queued on `s`; any capacity that holds its position takes it.
    pub fn restore(m: *const Model, s: hip.Stream, saved: *const Saved) !void {
        const lp = m.w.c.text.loop.?;
        if (saved.visits != m.w.p.n_visits or saved.passes != lp.passes or saved.hidden != m.w.c.text.hidden)
            return error.StateOfAnotherModel;
        if (saved.at == 0 or saved.at > m.context or saved.buf.len < m.snapshotBytes(saved.at)) return error.BadLoopSnapshot;
        try m.copyState(s, saved, false);
    }

    /// Waits for `s`, then frees the snapshot.
    pub fn drop(m: *const Model, s: hip.Stream, saved: *Saved) void {
        s.synchronize() catch {};
        saved.buf.free();
        m.gpa.destroy(saved);
    }
};

test {
    _ = @import("hip_engine_test.zig");
    _ = @import("hip_snapshot.zig");
}
