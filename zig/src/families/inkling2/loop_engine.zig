//! One-rank, text-only Inkling 2 Mini: the complete 48-visit CUDA forward.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const loop = @import("loop.zig");
const weights_ = @import("loop_weights.zig");
const ops = @import("ops.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const loop_math = @import("loop_math_cuda.zig");
const round = @import("loop_round.zig");
const dspark = @import("dspark.zig");
const kept_state = @import("kept_state.zig");

/// An attention call's rows at most: a prompt pass's attention runs in calls cut on this grid (loop_round.zig).
pub const prompt_rows: usize = 2048;
/// A prompt pass's rows: the row-wise kernels read each weight once for all of them (DSpark's taps keep 2048).
pub const pass_rows: usize = 8192;
pub const window_rows: usize = 16;
/// A shared forward's rows at most: several streams' windows in one pass (loop_round.zig).
pub const round_rows: usize = 128;
pub const Kernels = struct {
    glue: ops.Kernels,
    attn: attention.Kernels,
    moe: modelopt.Kernels,
    loop: loop_math.Kernels,
    sample_mod: cuda.Module,
    draws: cuda.sample.Draws,
    grammar_mask: cuda.Function,
    tfq3: ?cuda.tfq3.Kernels = null,
    tfq5: ?cuda.tfq5.Kernels = null,
    draft: ?dspark.Kernels = null,
    pub fn load(ctx: *const cuda.Context) !Kernels {
        return loadWith(ctx, false, false, 0, 0, 0);
    }
    pub fn loadWith(ctx: *const cuda.Context, has_tfq3: bool, has_tfq5: bool, hidden: usize, topk: usize, expert_inter: usize) !Kernels {
        const d = ctx.d;
        var glue = try ops.Kernels.load(d);
        errdefer glue.unload();
        var attn = try attention.Kernels.load(d);
        errdefer attn.unload();
        const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
        var moe = try modelopt.Kernels.load(d, sms);
        errdefer moe.unload();
        var lm = try loop_math.Kernels.load(d);
        errdefer lm.unload();
        var sample_mod = try cuda.Module.load(d, cuda.kernels.sample);
        errdefer sample_mod.unload();
        var tfq3: ?cuda.tfq3.Kernels = null;
        errdefer if (tfq3) |*tk| tk.unload();
        if (has_tfq3) {
            var tk = try cuda.tfq3.Kernels.load(d);
            errdefer tk.unload();
            try tk.reserve(256 * hidden, 0, 256 * topk * expert_inter);
            tfq3 = tk;
        }
        var tfq5: ?cuda.tfq5.Kernels = null;
        errdefer if (tfq5) |*tk| tk.unload();
        if (has_tfq5) {
            var tk = try cuda.tfq5.Kernels.load(d);
            errdefer tk.unload();
            try tk.reserveMoe(256 * topk * expert_inter);
            tfq5 = tk;
        }
        return .{
            .glue = glue,
            .attn = attn,
            .moe = moe,
            .loop = lm,
            .sample_mod = sample_mod,
            .draws = try cuda.sample.Draws.resolve(sample_mod),
            .grammar_mask = try sample_mod.function("tf_grammar_mask"),
            .tfq3 = tfq3,
            .tfq5 = tfq5,
        };
    }
    pub fn deinit(k: *Kernels) void {
        if (k.tfq5) |*tk| tk.unload();
        if (k.tfq3) |*tk| tk.unload();
        k.sample_mod.unload();
        if (k.draft) |*draft| draft.unload();
        k.loop.unload();
        k.moe.unload();
        k.attn.unload();
        k.glue.unload();
        k.* = undefined;
    }
};

const Scratch = struct {
    ids: u64,
    pos: u64,
    seg_of: u64,
    segs: u64,
    conv_segs: u64, // ops.ConvArgs.segs of every stream (int4 each), then their histories' addresses (u64 each)
    tiles: u64,
    blocks: [ops.max_blocks]u64 = @splat(0),
    partial_a: u64,
    partial_b: u64,
    prelude: u64,
    bank0: u64,
    bank1: u64,
    raw: u64, // three FP32 AR/gate rows per token
    zeta: u64, // each of a site's 3 gates' 64 BF16 bottleneck values per token, between its down and up halves
    messages: u64, // four FP32 message rows per token
    normalized: u64, // three BF16 rows per token
    t: u64,
    q_raw: u64,
    rel_raw: u64,
    sink: u64,
    gate: u64,
    k_raw: u64,
    v_raw: u64,
    k_conv: u64,
    v_conv: u64,
    k_dynamic: u64,
    v_dynamic: u64,
    q_prepared: u64,
    rel_prepared: u64,
    rel_table: u64,
    part_o: u64,
    part_ml: u64,
    attn_heads: u64,
    attn_out: u64,
    route_scores: u64,
    route_pick: u64,
    route_weights: u64,
    moe_out: u64,
    moe_scratch: u64,
    hidden: u64,
    logits: u64,
    taps: u64 = 0, // allocated only when a DSpark drafter attaches
};

/// A stream's rewind sites, its window's backup and history; its cache (K/V rows, conv states) is in Model.caches.
pub const Slot = struct { sites: cuda.DeviceBuffer, backup: cuda.DeviceBuffer, hist: cuda.DeviceBuffer };
pub const max_slots = 16;
pub const tap_layers = [4]u32{ 5, 23, 41, 48 };
/// Latest shared-forward row mapping; serves target features without copying the whole prompt.
pub const FeaturePart = struct { slot: usize, p0: usize, row0: usize, n: usize };
pub const FeatureView = struct { buffer: u64, offset: usize, row_bytes: usize };
/// A slot's allocation sizes: its stride in Model.caches, four rewind sites a visit, its backup and history.
pub fn slotAllocs(layout: *const loop.CacheLayout, w: *const weights_.Weights) [4]usize {
    const c = w.c.text;
    const kv: usize = @as(usize, c.local.kv) * c.local.dim;
    const visits: usize = w.p.n_visits;
    const cache: usize = std.mem.alignForward(usize, @intCast(layout.bytes), 256);
    const backup: usize = @intCast(layout.bytes - layout.at(0).conv_offset);
    return .{ cache, visits * 4 * @sizeOf(ops.RewindSite), backup, visits * (2 * kv + 2 * c.hidden) * window_rows * 4 };
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    w: *const weights_.Weights,
    context: usize,
    pass_rows: usize = pass_rows,
    layout: loop.CacheLayout,
    caches: cuda.DeviceBuffer = undefined, // every slot's cache, slot i at i * slotAllocs()[0]: a slot is an offset
    slots: [max_slots]Slot = undefined,
    n_slots: usize = 0,
    slot: usize = 0, // the slot snapshots and rewinds use; forwards share the scratch
    recorded: [max_slots]bool = @splat(false), // slots whose `backup` and `hist` hold their last window
    s: Scratch = undefined,
    taps_buf: ?cuda.DeviceBuffer = null,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    taps: u64 = 0,
    dflash2_active: bool = false,
    dflash2_taps_buf: ?cuda.DeviceBuffer = null,
    feature_parts: [max_slots]FeaturePart = undefined,
    feature_count: usize = 0,
    graphs: @import("loop_graphs.zig").Graphs = .{},

    /// Bytes between two slots' caches in `caches`.
    pub fn stride(m: *const Model) usize {
        return slotAllocs(&m.layout, m.w)[0];
    }
    /// The current forward's four normalized hidden-state taps, packed [row][tap][hidden] BF16.
    pub fn prepareDFlashTaps(m: *Model) !void {
        if (m.taps != 0) return error.TapsAlreadyPrepared;
        m.dflash2_taps_buf = try cuda.DeviceBuffer.alloc(m.d, m.pass_rows * tap_layers.len * m.w.c.text.hidden * 2);
        m.taps = m.dflash2_taps_buf.?.ptr;
    }
    pub fn clearDFlashTaps(m: *Model) void {
        m.taps = 0;
        m.feature_count = 0;
        m.dflash2_active = false;
        m.graphs.release(&m.dflash2_taps_buf, "the target's DFlash2 tap buffer still had pending readers");
    }
    pub fn tapRowBytes(m: *const Model) usize {
        return tap_layers.len * m.w.c.text.hidden * 2;
    }
    /// One pitched copy leaves all four taps in the drafter's row-major layout on the target stream.
    pub fn captureTap(m: *Model, s: cuda.Stream, src: u64, rows: usize, row0: usize, channel: usize) !void {
        if (m.taps == 0 or channel >= tap_layers.len or rows == 0 or row0 > m.pass_rows or rows > m.pass_rows - row0) return error.BadTapCapture;
        const width = m.w.c.text.hidden * 2;
        const transfer: cuda.abi.Memcpy2D = .{
            .src = src,
            .src_pitch = width,
            .dst = m.taps + row0 * m.tapRowBytes() + channel * width,
            .dst_pitch = m.tapRowBytes(),
            .width = width,
            .height = rows,
        };
        try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&transfer, s.handle), "cuMemcpy2DAsync target DFlash2 tap");
    }
    /// Features are valid only for the requested contiguous rows of the most recent shared forward on this stream.
    pub fn tapFeatures(m: *const Model, slot: usize, start: usize, count: usize) !FeatureView {
        if (m.taps == 0 or count == 0) return error.DraftFeaturesUnsupported;
        for (m.feature_parts[0..m.feature_count]) |part| {
            if (part.slot != slot) continue;
            if (start < part.p0 or start - part.p0 > part.n or count > part.n - (start - part.p0)) return error.DraftFeatureRows;
            const row = part.row0 + (start - part.p0);
            return .{ .buffer = m.taps, .offset = row * m.tapRowBytes(), .row_bytes = m.tapRowBytes() };
        }
        return error.DraftFeatureStream;
    }
    pub fn slotBase(m: *const Model) u64 {
        return m.caches.ptr + m.slot * m.stride();
    }

    /// Grows to `n` slots as one transaction: caches, moved slots' site tables and new slots staged, fenced, then live.
    pub fn addSlots(m: *Model, s: cuda.Stream, n: usize) !void {
        if (n > max_slots) return error.TooManySlots;
        if (n <= m.n_slots) return;
        const old = m.n_slots;
        const st = m.stride();
        var fresh: [max_slots]Slot = undefined;
        var made: usize = 0;
        errdefer for (fresh[0..made]) |*x| freeSlot(x);
        while (old + made < n) : (made += 1) fresh[made] = try m.newSlot();
        var moved: [max_slots]cuda.DeviceBuffer = undefined; // the old slots' site tables, at their new addresses
        var remade: usize = 0;
        errdefer for (moved[0..remade]) |*b| b.free();
        while (remade < old) : (remade += 1) moved[remade] = try cuda.DeviceBuffer.alloc(m.d, slotAllocs(&m.layout, m.w)[1]);
        var caches = try cuda.DeviceBuffer.alloc(m.d, n * st);
        errdefer caches.free();
        errdefer cuda.completion.drain(m.d, s, "inkling2: a failed slot grow did not drain"); // before any staged free
        if (old > 0) try m.copy(s, caches.ptr, m.caches.ptr, old * st);
        const conv0 = m.layout.at(0).conv_offset;
        for (0..n) |i| {
            const base = caches.ptr + i * st;
            if (i < old) {
                try m.uploadSites(s, base, moved[i].ptr);
            } else {
                try m.uploadSites(s, base, fresh[i - old].sites.ptr);
                try m.zeros(s, base + conv0, m.layout.bytes - conv0);
            }
        }
        try s.synchronize();
        m.graphs.drop();
        if (old > 0) m.caches.free(); // commit: nothing below can fail
        m.caches = caches;
        for (m.slots[0..old], moved[0..old]) |*slot, b| {
            slot.sites.free();
            slot.sites = b;
        }
        @memcpy(m.slots[old..n], fresh[0..made]);
        m.n_slots = n;
    }

    /// Startup, before any stream runs: frees every slot, so the next grow allocates the final arena alone.
    pub fn dropSlots(m: *Model, s: cuda.Stream) !void {
        if (m.n_slots == 0) return;
        try s.synchronize();
        m.graphs.drop();
        for (m.slots[0..m.n_slots]) |*x| freeSlot(x);
        m.caches.free();
        m.n_slots = 0;
    }

    /// A slot's rewind sites (its cache at `base`) into the table at `dst`.
    fn uploadSites(m: *const Model, s: cuda.Stream, base: u64, dst: u64) !void {
        const kv: usize = @as(usize, m.w.c.text.local.kv) * m.w.c.text.local.dim;
        const conv0 = m.layout.at(0).conv_offset;
        var sites: [config.max_visits * 4]ops.RewindSite = undefined;
        for (0..m.w.p.n_visits) |v| for (0..4) |site| {
            const c = if (site < 2) kv else m.w.c.text.hidden;
            const state = m.convAt(base, @intCast(v), site);
            sites[v * 4 + site] = .{ .state = state, .hist = @intCast(histOffset(m, @intCast(v), site)), .backup = @intCast(state - (base + conv0)), .c = @intCast(c) };
        };
        try m.upload(s, dst, std.mem.sliceAsBytes(sites[0 .. m.w.p.n_visits * 4]));
    }

    /// A slot's own allocations, sized by slotAllocs: its rewind-site table, window backup and history.
    pub fn newSlot(m: *const Model) !Slot {
        const sizes = slotAllocs(&m.layout, m.w);
        var sites = try cuda.DeviceBuffer.alloc(m.d, sizes[1]);
        errdefer sites.free();
        var backup = try cuda.DeviceBuffer.alloc(m.d, sizes[2]);
        errdefer backup.free();
        const hist = try cuda.DeviceBuffer.alloc(m.d, sizes[3]);
        return .{ .sites = sites, .backup = backup, .hist = hist };
    }
    pub fn freeSlot(slot: *Slot) void {
        for ([3]*cuda.DeviceBuffer{ &slot.hist, &slot.backup, &slot.sites }) |b| b.free();
    }

    fn alloc(m: *Model, bytes: usize) !u64 {
        var b = try cuda.DeviceBuffer.alloc(m.d, @max(bytes, 256));
        errdefer b.free();
        try m.buffers.append(m.gpa, b);
        return b.ptr;
    }
    pub fn upload(m: *const Model, s: cuda.Stream, dst: u64, bytes: []const u8) !void {
        try cuda.copy_source.enqueue(m.d, dst, bytes, s);
    }

    pub fn copy(m: *const Model, s: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, s.handle), "cuMemcpyDtoDAsync");
    }

    fn zeros(m: *const Model, s: cuda.Stream, ptr: u64, bytes: usize) !void {
        try m.d.check(m.d.api.cuMemsetD8Async(ptr, 0, bytes, s.handle), "cuMemsetD8Async");
    }

    pub fn layerGeometry(m: *const Model, layer: u32) attention.Layer {
        return if (config.isGlobal(layer))
            attention.Layer.global(@intCast(m.context))
        else
            attention.Layer.sliding(m.w.c.text.window, @intCast(@min(prompt_rows, m.context)));
    }

    pub fn cacheOf(m: *const Model, visit: u32) attention.Cache {
        const slot = m.layout.at(visit);
        const base = m.slotBase() + slot.kv_offset;
        return .{ .k = base, .v = base + slot.kv_bytes / 2 };
    }

    pub fn convOf(m: *const Model, visit: u32, site: usize) u64 {
        return m.convAt(m.slotBase(), visit, site);
    }

    /// A conv site's state in the slot cache at `base`.
    fn convAt(m: *const Model, base: u64, visit: u32, site: usize) u64 {
        const c = m.w.c.text;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const h: usize = c.hidden;
        const widths = [4]usize{ kv, kv, h, h };
        var at = base + m.layout.at(visit).conv_offset;
        for (0..site) |i| at += 3 * widths[i] * 4;
        return at;
    }

    pub fn histOf(m: *const Model, visit: u32, site: usize) u64 {
        return m.slots[m.slot].hist.ptr + histOffset(m, visit, site);
    }

    /// A conv site's rows in a slot's history, bytes from its start.
    fn histOffset(m: *const Model, visit: u32, site: usize) usize {
        const c = m.w.c.text;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const h: usize = c.hidden;
        const widths = [4]usize{ kv, kv, h, h };
        var at: usize = visit * window_rows * (2 * kv + 2 * h) * 4;
        for (0..site) |i| at += window_rows * widths[i] * 4;
        return at;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, w: *const weights_.Weights, context: usize) !Model {
        const layout = try loop.CacheLayout.init(&w.c.text, &w.p, @intCast(context));
        var m: Model = .{
            .gpa = gpa,
            .d = d,
            .w = w,
            .context = context,
            .pass_rows = @import("loop_prompt_rows.zig").read(prompt_rows, pass_rows),
            .layout = layout,
        };
        errdefer m.deinitBuffers();
        const c = w.c.text;
        const h: usize = c.hidden;
        const q: usize = @as(usize, c.global.q) * c.global.dim;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const rows = m.pass_rows;
        const rel_rows = prompt_rows * c.global.q * attention.extent;
        const local = attention.Layer.sliding(c.window, @intCast(@min(prompt_rows, context)));
        const global = attention.Layer.global(@intCast(context));
        const local_slots = attention.slotsFor(local, context);
        const global_slots = attention.slotsFor(global, context);
        const part_slots = prompt_rows * @max(c.local.q * local_slots, c.global.q * global_slots);
        m.s = .{
            .ids = try m.alloc(rows * 4),
            .pos = try m.alloc(rows * 4),
            .seg_of = try m.alloc(rows * 4),
            .segs = try m.alloc(max_slots * @sizeOf(attention.Seg)),
            .conv_segs = try m.alloc(max_slots * (16 + 8)),
            .tiles = try m.alloc(max_slots * 2 * 128 * @sizeOf(attention.Tile)),
            .partial_a = try m.alloc(rows * h * 2),
            .partial_b = try m.alloc(rows * h * 2),
            .prelude = try m.alloc(rows * h * 2),
            .bank0 = try m.alloc(rows * h * 2),
            .bank1 = try m.alloc(rows * h * 2),
            .raw = try m.alloc(3 * rows * h * 4),
            .zeta = try m.alloc(3 * rows * loop_math.rank * 2),
            .messages = try m.alloc(4 * rows * h * 4),
            .normalized = try m.alloc(3 * rows * h * 2),
            .t = try m.alloc(rows * h * 4),
            .q_raw = try m.alloc(rows * q * 2),
            .rel_raw = try m.alloc(rows * c.global.q * c.d_rel * 2),
            .sink = try m.alloc(rows * c.global.q * 2),
            .gate = try m.alloc(rows * q * 2),
            .k_raw = try m.alloc(rows * kv * 2),
            .v_raw = try m.alloc(rows * kv * 2),
            .k_conv = try m.alloc(rows * kv * 2),
            .v_conv = try m.alloc(rows * kv * 2),
            .k_dynamic = try m.alloc(rows * c.global.kv * config.conv_taps * 4),
            .v_dynamic = try m.alloc(rows * c.global.kv * config.conv_taps * 4),
            .q_prepared = try m.alloc(rows * q * 2),
            .rel_prepared = try m.alloc(rows * c.global.q * c.d_rel * 2),
            .rel_table = try m.alloc(rel_rows * 2),
            .part_o = try m.alloc(part_slots * attention.head_dim * 4),
            .part_ml = try m.alloc(part_slots * 8),
            .attn_heads = try m.alloc(rows * q * 2),
            .attn_out = try m.alloc(rows * h * 2),
            .route_scores = try m.alloc(rows * c.experts * 4),
            .route_pick = try m.alloc(rows * c.experts * 4),
            .route_weights = try m.alloc(rows * c.experts * 4),
            .moe_out = try m.alloc(rows * h * 2),
            .moe_scratch = try m.alloc(try modelopt.scratchBytes(rows, c.topk, h, c.expert_inter)),
            .hidden = try m.alloc(rows * h * 2),
            .logits = try m.alloc(round_rows * c.unpadded_vocab * 4),
        };
        for (0..ops.max_blocks) |i| m.s.blocks[i] = try m.alloc(rows * h * 2);
        try @import("cuda_pack.zig").callPaused(Model.addSlots, .{ &m, s, 1 });
        return m;
    }

    pub fn prepareTaps(m: *Model) !void {
        if (m.taps_buf == null) {
            m.taps_buf = try cuda.DeviceBuffer.alloc(m.d, prompt_rows * dspark.taps.len * m.w.c.text.hidden * 2);
        }
        m.s.taps = m.taps_buf.?.ptr;
    }

    pub fn clearTaps(m: *Model) void {
        m.s.taps = 0;
        m.graphs.release(&m.taps_buf, "the target's tap buffer still had pending readers");
    }

    fn deinitBuffers(m: *Model) void {
        for (m.buffers.items) |*b| b.free();
        m.buffers.deinit(m.gpa);
    }

    pub fn deinit(m: *Model) void {
        m.graphs.deinit(m.gpa);
        m.clearDFlashTaps();
        m.clearTaps();
        m.deinitBuffers();
        for (m.slots[0..m.n_slots]) |*slot| freeSlot(slot);
        if (m.n_slots > 0) m.caches.free();
        m.* = undefined;
    }

    pub fn reset(m: *const Model, s: cuda.Stream) !void {
        try m.zeros(s, m.slotBase() + m.layout.at(0).conv_offset, m.layout.bytes - m.layout.at(0).conv_offset);
    }

    pub fn rewind(m: *const Model, k: *const Kernels, s: cuda.Stream, kept: usize) !void {
        if (kept > window_rows) return error.WindowTooWide;
        if (!m.recorded[m.slot]) return error.RewindOfAnotherSlot;
        const slot = &m.slots[m.slot];
        try ops.rewind(&k.glue, s, slot.sites.ptr, m.w.p.n_visits * 4, m.w.c.text.hidden, slot.backup.ptr, slot.hist.ptr, 0, 0, kept);
    }

    pub fn arBlocks(m: *const Model, blocks: []const u64, partial: u64, query: u64, out: u64, nq: usize, partial_bf16: bool, rows: usize) loop_math.ArArgs {
        var a: loop_math.ArArgs = .{
            .partial = partial,
            .query = query,
            .out = out,
            .n_blocks = @intCast(blocks.len),
            .partial_bf16 = @intFromBool(partial_bf16),
            .nq = @intCast(nq),
            .rows = @intCast(rows),
            .c = @intCast(m.w.c.text.hidden),
            .eps = m.w.c.text.eps,
        };
        for (blocks, 0..) |b, i| a.blocks[i] = b;
        return a;
    }

    pub fn mixArgs(m: *const Model, blocks: []const u64, partial: u64, query: u64, norms: [3]u64, out: u64, nq: usize, partial_bf16: bool, rows: usize) ops.MixArgs {
        var a: ops.MixArgs = .{
            .partial = partial,
            .query = query,
            .out = out,
            .n_blocks = @intCast(blocks.len),
            .partial_bf16 = @intFromBool(partial_bf16),
            .nq = @intCast(nq),
            .rows = @intCast(rows),
            .c = @intCast(m.w.c.text.hidden),
            .eps = m.w.c.text.eps,
        };
        for (blocks, 0..) |b, i| a.blocks[i] = b;
        a.norm = norms;
        return a;
    }

    /// One prompt chunk or one decode window of the current slot. `record` keeps every convolution input for rollback.
    pub fn forward(m: *Model, k: *const Kernels, s: cuda.Stream, tokens: []const u32, p0: usize, head0: usize, heads: usize, record: bool) !void {
        if (tokens.len == 0 or tokens.len > m.pass_rows or (!record and heads > window_rows)) return error.BadLoopRows;
        if (record and tokens.len > window_rows) return error.WindowTooWide;
        return round.forward(m, k, s, &.{.{ .slot = m.slot, .p0 = p0, .tokens = tokens }}, head0, heads, record);
    }

    pub const Chain = round.Chain;
    pub const forwardChains = round.captured;

    pub const Saved = struct {
        at: u32,
        visits: u32,
        passes: u32,
        hidden: u32,
        buf: cuda.DeviceBuffer,
    };

    /// Every visit's caches as the shared kept-state walk sees them: head-major `[kv head][ring][dim]` (attention.cu).
    pub fn keptVisits(m: *const Model, out: *[config.max_visits]kept_state.Visit) []const kept_state.Visit {
        for (out[0..m.w.p.n_visits], m.w.p.visits[0..m.w.p.n_visits]) |*kv, visit| {
            const layer = m.w.p.at(visit.layer);
            const cache = m.cacheOf(visit.cache_slot);
            const ring = m.layerGeometry(visit.layer).ring;
            kv.* = .{ .k = cache.k, .v = cache.v, .heads = layer.heads.kv, .ring = ring, .row = @as(u64, layer.heads.dim) * 2, .global = layer.kind == .global };
        }
        return out[0..m.w.p.n_visits];
    }

    /// Compact bytes for all valid K/V rows and every convolution state of all 48 visits.
    pub fn snapshotBytes(m: *const Model, at: usize) u64 {
        var visits: [config.max_visits]kept_state.Visit = undefined;
        return m.layout.bytes - m.layout.at(0).conv_offset + kept_state.bytes(m.keptVisits(&visits), m.w.c.text.window, at);
    }

    fn copyState(m: *const Model, s: cuda.Stream, saved: *const Saved, out: bool) !void {
        var visits: [config.max_visits]kept_state.Visit = undefined;
        var walk = kept_state.Walk.init(m.keptVisits(&visits), m.w.c.text.window, saved.at);
        while (walk.next()) |p| {
            const kept = saved.buf.ptr + p.offset;
            try m.copy(s, if (out) kept else p.cache, if (out) p.cache else kept, p.len);
        }
        const conv = m.slotBase() + m.layout.at(0).conv_offset;
        const bytes = m.layout.bytes - m.layout.at(0).conv_offset;
        const off = saved.buf.ptr + walk.offset;
        try m.copy(s, if (out) off else conv, if (out) conv else off, bytes);
    }

    pub fn blank(m: *const Model, at: u32) !*Saved {
        if (at == 0 or at > m.context) return error.NotAtMark;
        const saved = try m.gpa.create(Saved);
        errdefer m.gpa.destroy(saved);
        const lp = m.w.c.text.loop.?;
        saved.* = .{ .at = at, .visits = m.w.p.n_visits, .passes = lp.passes, .hidden = m.w.c.text.hidden, .buf = try cuda.DeviceBuffer.alloc(m.d, @intCast(@max(snapshotBytes(m, at), 256))) };
        errdefer saved.buf.free();
        return saved;
    }

    pub fn save(m: *const Model, s: cuda.Stream, at: u32) !*Saved {
        const saved = try m.blank(at);
        errdefer m.gpa.destroy(saved);
        errdefer saved.buf.free();
        try m.copyState(s, saved, true);
        return saved;
    }
    pub fn restore(m: *const Model, s: cuda.Stream, saved: *const Saved) !void {
        const lp = m.w.c.text.loop.?;
        if (saved.visits != m.w.p.n_visits or saved.passes != lp.passes or saved.hidden != m.w.c.text.hidden)
            return error.StateOfAnotherModel;
        if (saved.at == 0 or saved.at > m.context or saved.buf.len < snapshotBytes(m, saved.at)) return error.BadLoopSnapshot;
        var visits: [config.max_visits]kept_state.Visit = undefined;
        if (!kept_state.fits(m.keptVisits(&visits), m.w.c.text.window, saved.at)) return error.BadLoopSnapshot;
        try m.copyState(s, saved, false);
    }

    pub fn drop(m: *const Model, s: cuda.Stream, saved: *Saved) void {
        s.synchronize() catch {};
        saved.buf.free();
        m.gpa.destroy(saved);
    }
};

test "DFlash2 target feature views preserve stream rows and reject stale ranges" {
    var w: weights_.Weights = undefined;
    w.c.text.hidden = 2304;
    var m: Model = .{ .gpa = std.testing.allocator, .d = undefined, .w = &w, .context = 64, .layout = undefined, .taps = 0x1000 };
    m.feature_count = 2;
    m.feature_parts[0] = .{ .slot = 1, .p0 = 8, .row0 = 3, .n = 5 };
    m.feature_parts[1] = .{ .slot = 2, .p0 = 20, .row0 = 8, .n = 2 };
    const row_bytes = 4 * 2304 * 2;
    const view = try m.tapFeatures(1, 10, 3);
    try std.testing.expectEqual(@as(u64, 0x1000), view.buffer);
    try std.testing.expectEqual(5 * row_bytes, view.offset);
    try std.testing.expectEqual(row_bytes, view.row_bytes);
    const other = try m.tapFeatures(2, 21, 1);
    try std.testing.expectEqual(9 * row_bytes, other.offset);
    try std.testing.expectError(error.DraftFeatureRows, m.tapFeatures(1, 7, 1));
    try std.testing.expectError(error.DraftFeatureRows, m.tapFeatures(1, 12, 2));
    try std.testing.expectError(error.DraftFeatureStream, m.tapFeatures(3, 8, 1));
    try std.testing.expectError(error.DraftFeaturesUnsupported, m.tapFeatures(1, 8, 0));
}
