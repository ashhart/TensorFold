//! Muse Glimmer 1.5 on one HIP device: lossless W4A16 weights, verbatim BF16 paged KV, scratch, and forward.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
pub const kv = @import("kv.zig");
const plan = @import("plan.zig");
const Scratch = plan.Scratch;
const Round = plan.Round;
const Part = plan.Part;

const Allocator = std.mem.Allocator;
const DeviceBuffer = hip.DeviceBuffer;
const attn = hip.mg_attention;

/// Rows a decode or verify forward takes at most (all streams' windows together).
pub const round_rows = 256;
/// Default prompt chunk on gfx12 (fills 64 CUs on prefill attention); narrows if VRAM is tight.
pub const default_chunk: usize = 4096;
/// Device bytes kept free past the planned buffers.
const reserve: usize = 768 << 20;
/// What `grow` leaves free past the reserve: a full load's transients (prefill, drafts, images) still leave this much.
const floor: usize = 256 << 20;

/// Rows of one stream in a forward: its page table row, its tokens and the position of the first.
pub const Segment = struct {
    slot: usize,
    tokens: []const u32,
    p0: usize,
    /// Image rows (bf16 [n, hidden], already normed) replacing placeholder rows after the embedding norm.
    splice: ?Splice = null,
};

/// Vision splice hook: `spans` copy rows of `rows` over the segment's rows.
pub const Splice = ops.Splice;

/// DFlash-2 taps: `h` is bf16 [rows, hidden], the output of layer `layer` for the forward's rows in segment order.
pub const TapSink = struct {
    ctx: *anyopaque,
    layers: []const u32,
    take: *const fn (ctx: *anyopaque, layer: u32, h: u64, segments: []const Segment, stream: hip.Stream) anyerror!void,
    takePlan: ?*const fn (ctx: *anyopaque, layer: u32, h: u64, pos: u64, slot: u64, rows: usize, stream: hip.Stream) anyerror!void = null,
};

pub const Engine = struct {
    gpa: Allocator,
    io: std.Io,
    driver: hip.Runtime,
    ctx: hip.Context,
    stream: hip.Stream,
    blas: hip.blas.Blas,
    ops: ops.Ops,
    w: wts.Weights,
    launcher: hip.Launcher,
    arena: hip.Arena,
    drawer: serve.draw.Drawer,
    scratch: Scratch,
    meta: [2]hip.HostBuffer,
    meta_done: [2]hip.abi.Event = .{ null, null },
    meta_state: [2]MetaState = .{ .free, .free },
    meta_idx: u1 = 0,
    kv: kv.Kv,
    /// Whether `size` has made the scratch, the metadata buffer and the pages.
    sized: bool = false,
    /// The round's verify groups and, per layer kind, its partials' chunk stride and verify blocks.
    round: Round = .{},
    graphs: Graphs,
    graphs_on: bool = true,
    calibrating: bool = false,
    /// Co-resident row ranges for fused tf_mg_nv4_tail_r16 / _r32 (checked via occupancy at open).
    tail_r16_ok: bool = false,
    tail_r32_ok: bool = false,
    chunk: usize,
    window: usize,
    taps: ?TapSink = null,
    /// The prompt cache's host bytes and the states it keeps at most (0: any number).
    cache_bytes: usize = 0,
    cache_slots: usize = 0,
    /// What the global pages were sized in, for the startup line.
    budget: Budget = .{},

    /// Metadata host-slot completion state: ready to fill, guarded by `meta_done[i]`, or needing a full stream drain.
    pub const MetaState = enum { free, recorded, unverified };

    /// Device bytes the global pages could take, and the bytes held back from them.
    pub const Budget = struct { room: usize = 0, reserve: usize = 0 };

    /// `cache_gib`: --prompt-cache-gib (null: default pinned host cache); `spare`, `stream_spare`: drafter bytes.
    pub const Options = struct { window: usize, streams: usize, chunk: usize = default_chunk, fixed: bool = false, narrow: bool = false, cache_gib: ?f64 = null, cache_slots: usize = 0, spare: usize = 0, stream_spare: usize = 0 };

    /// `open` then `size`: the weights, then the pages in what the device has left.
    pub fn load(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: Options) !*Engine {
        const e = try open(a, io, dev, dir);
        errdefer e.deinit();
        try e.size(o);
        return e;
    }

    /// The device, kernels and weights; no pages until `size` (what else the device holds loads in between).
    pub fn open(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8) !*Engine {
        const e = try a.create(Engine);
        errdefer a.destroy(e);
        e.* = .{ .gpa = a, .io = io, .driver = undefined, .ctx = undefined, .stream = undefined, .blas = undefined, .ops = undefined, .w = undefined, .launcher = undefined, .arena = undefined, .drawer = undefined, .scratch = undefined, .meta = undefined, .kv = undefined, .graphs = initGraphs(a), .graphs_on = dev.policy.graphsOn(), .chunk = 0, .window = 0 };
        errdefer e.graphs.deinit();
        e.driver = try hip.Runtime.open();
        errdefer e.driver.close();
        _ = try hip.Device.kernelCaps(&e.driver, dev.index);
        e.ctx = try hip.Context.init(&e.driver, dev.index);
        errdefer e.ctx.deinit();
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();
        e.blas = try hip.blas.Blas.open(e.stream);
        errdefer e.blas.close();
        e.ops = try ops.Ops.load(&e.driver, dev.index);
        errdefer e.ops.unload();
        e.launcher = try hip.Launcher.load(&e.driver, dev.policy.choices(), hip.kernels.images);
        errdefer e.launcher.unload();
        if (!e.launcher.nvfp4_wmma.wmma12 or !e.launcher.mg_prefill.gfx12 or !e.launcher.mg_attention.served) {
            return error.MuseGlimmerHipNeedsGfx12;
        }
        e.tail_r16_ok, e.tail_r32_ok = tailOccupancy(&e.driver, &e.ctx, &e.ops);
        e.w = try wts.load(a, io, &e.driver, dir, &e.launcher.nvfp4_wmma, e.stream);
        errdefer e.w.deinit();
        e.arena = try hip.Arena.init(&e.driver, 8 << 20);
        errdefer e.arena.deinit();
        e.drawer = try serve.draw.Drawer.init(a, &e.driver, .f32, c.vocab, round_rows);
        errdefer e.drawer.deinit();
        return e;
    }

    /// The scratch, a ring a stream, the wide ring and the prompt cache, then every byte left as shared global pages.
    pub fn size(e: *Engine, o: Options) !void {
        if (e.sized) return error.Invalid;
        if (o.window == 0 or o.streams == 0 or o.chunk < round_rows) return error.Invalid;
        try e.ctx.makeCurrent();
        const free = (try e.ctx.memInfo()).free -| reserve -| o.spare;
        const chunk = plan.pickChunk(free, o.window, o.streams, o.chunk, o.narrow, o.stream_spare);
        const fit = plan.fitStreams(free, o.window, o.streams, chunk, o.stream_spare);
        if (fit == 0 or (o.fixed and fit != o.streams)) return error.MuseGlimmerCachesDoNotFit;
        const left = free - plan.fixedBytes(o.window, fit, chunk, o.stream_spare);
        const cache = try cacheAsked(o.cache_gib) orelse default_cache;
        const pages = @min(left / kv.fullPageBytes(), fit * kv.pagesFor(o.window), plan.max_pages);
        e.budget = .{ .room = left, .reserve = reserve };
        e.chunk = chunk;
        e.window = o.window;
        e.scratch.buffer = try DeviceBuffer.alloc(&e.driver, Scratch.bytes(chunk, o.window));
        errdefer e.scratch.buffer.free();
        _ = try Scratch.plan(chunk, o.window, &e.scratch);
        try check(&e.driver, e.driver.api.hipMemset(@ptrFromInt(e.scratch.post_ticket), 0, 2 * @sizeOf(u32)));
        e.meta[0] = try hip.HostBuffer.alloc(&e.driver, plan.metaBytes(chunk));
        errdefer e.meta[0].free();
        e.meta[1] = try hip.HostBuffer.alloc(&e.driver, plan.metaBytes(chunk));
        errdefer e.meta[1].free();
        try check(&e.driver, e.driver.api.hipEventCreateWithFlags(&e.meta_done[0], hip.abi.event_disable_timing));
        errdefer _ = e.driver.api.hipEventDestroy(e.meta_done[0]);
        try check(&e.driver, e.driver.api.hipEventCreateWithFlags(&e.meta_done[1], hip.abi.event_disable_timing));
        errdefer _ = e.driver.api.hipEventDestroy(e.meta_done[1]);
        e.cache_bytes = cache;
        e.cache_slots = o.cache_slots;
        e.kv = try kv.Kv.init(e.gpa, &e.driver, kv.Plan.of(o.window, chunk, round_rows, fit, pages));
        e.sized = true;
    }

    /// Once all else has loaded: the free bytes past `keep`, the reserve and the floor become more pages.
    pub fn grow(e: *Engine, keep: usize) !usize {
        const free = (try e.ctx.memInfo()).free;
        const fit = e.kv.plan.streams;
        const most = @min(fit * kv.pagesFor(e.window), plan.max_pages);
        const avail = free -| reserve -| floor -| keep;
        const pages = @min(avail / kv.fullPageBytes(), most);
        if (pages <= e.kv.plan.pages) return 0;
        const had = e.kv.plan.pages;
        try e.stream.synchronize();
        e.meta_state = .{ .free, .free };
        try e.kv.grow(e.gpa, &e.driver, @intCast(pages));
        e.budget = .{ .room = avail, .reserve = reserve + floor };
        // captured graphs hold the old pages' addresses
        e.graphs.deinit();
        e.graphs = initGraphs(e.gpa);
        return pages - had;
    }

    pub fn deinit(e: *Engine) void {
        e.ctx.makeCurrent() catch {};
        const drained = if (e.stream.synchronize()) |_| true else |_| false;
        if (e.graphs.rounds > 0) {
            std.log.info("muse_glimmer HIP graphs: captured={d} replayed={d} rounds={d}", .{ e.graphs.captured, e.graphs.replayed, e.graphs.rounds });
        }
        e.graphs.deinit();
        if (e.sized) {
            e.kv.deinit(e.gpa);
            for (e.meta_done) |ev| if (ev != null) {
                _ = e.driver.api.hipEventDestroy(ev);
            };
            if (drained or e.meta_state[1] == .free) e.meta[1].free();
            if (drained or e.meta_state[0] == .free) e.meta[0].free();
            e.scratch.buffer.free();
        }
        e.drawer.deinit();
        e.arena.deinit();
        e.launcher.unload();
        e.w.deinit();
        e.ops.unload();
        e.blas.close();
        e.stream.deinit();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    /// Streams the pages were planned for: one page table row each.
    pub fn streams(e: *const Engine) usize {
        return e.kv.plan.streams;
    }

    pub fn drawOps(e: *Engine) hip.ops.Ops {
        return .{ .l = &e.launcher, .bf16 = true, .stream = e.stream.handle, .arena = &e.arena };
    }

    /// out = x times the records via lossless W4A16 WMMA for decode/verify rows.
    fn projectDecode(e: *Engine, x: u64, ps: []const ops.Proj, outs: []const u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !void {
        var wp: [hip.nvfp4_wmma.most_parts]hip.nvfp4_wmma.Part = undefined;
        for (ps, outs, 0..) |p, o, i| wp[i] = p.part(o);
        return e.launcher.nvfp4_wmma.go(&e.driver, x, k, rows, k, wp[0..ps.len], epi, e.stream.handle);
    }

    /// o = x . p via lossless W4A16 WMMA, then h += rms(o)*pw; x = rms(h)*nw (fused tail when co-resident).
    fn projectAddDecode(e: *Engine, x: u64, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        const fused_ok = p.n == ops.tail_width and ((rows <= 16 and e.tail_r16_ok) or (rows > 16 and rows <= 32 and e.tail_r32_ok));
        if (fused_ok) {
            return e.ops.projectTail(e.stream, x, k, rows, p.part(d.o), .{ .h = d.h, .pw = pw, .nw = nw, .x = d.x, .ticket = d.post_ticket, .peps = cfg.post_norm_eps, .neps = cfg.rms_norm_eps });
        }
        try e.projectDecode(x, &.{p}, &.{d.o}, k, rows, .bf16);
        return e.ops.postAddRms(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.x, rows, c.hidden);
    }

    /// out = x times the records via lossless W4A16 BF16 prompt GEMM.
    fn projectPrompt(e: *Engine, x: u64, ps: []const ops.Proj, outs: []const u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !void {
        return e.projectPromptLd(x, k, ps, outs, k, rows, epi);
    }

    fn projectPromptLd(e: *Engine, x: u64, ldx: usize, ps: []const ops.Proj, outs: []const u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !void {
        var wp: [hip.nvfp4_wmma.most_parts]hip.nvfp4_wmma.Part = undefined;
        for (ps, outs, 0..) |p, o, i| wp[i] = p.part(o);
        var a = try plan.gemmArgs(x, wp[0..ps.len], k, rows, epi);
        a.ldx = @intCast(ldx);
        if (epi == .swiglu) return e.launcher.mg_prefill.swiglu(&e.driver, a, e.stream.handle);
        try e.launcher.mg_prefill.gemm(&e.driver, a, e.stream.handle);
    }

    /// o = x . p via lossless BF16 prompt GEMM, then h += rms(o)*pw; x = rms(h)*nw.
    fn projectAddPrompt(e: *Engine, x: u64, ldx: usize, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        try e.projectPromptLd(x, ldx, &.{p}, &.{d.o}, k, rows, .bf16);
        return e.ops.postAddRms(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.x, rows, c.hidden);
    }

    /// Prompt attention stride (+32 bf16 avoids 4 KiB banking by reusing dead `d.k + d.v` after `d.att`).
    fn attStride(e: *const Engine, rows: usize, prompt: bool) usize {
        if (!prompt) return c.q_width;
        const pad = c.q_width + 32;
        return if (rows * pad * 2 <= e.scratch.act - e.scratch.att) pad else c.q_width;
    }

    /// Whether `seg`'s prompt rows and their sliding window fit in `seg.slot`'s own ring without aliasing.
    pub fn fitsRing(e: *const Engine, seg: Segment) bool {
        return attn.spanPages(@intCast(seg.p0), @intCast(seg.tokens.len), c.sliding_window) <= e.kv.plan.wrap;
    }

    /// The rows' ids, positions, table rows and verify groups to the device; the round's plan per layer kind.
    pub fn uploadMeta(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool) !void {
        const idx = e.meta_idx;
        switch (e.meta_state[idx]) {
            .free => {},
            .recorded => try check(&e.driver, e.driver.api.hipEventSynchronize(e.meta_done[idx])),
            .unverified => try e.stream.synchronize(),
        }
        if (e.meta_state[idx] == .unverified) e.meta_state = .{ .free, .free } else e.meta_state[idx] = .free;
        e.meta_idx ^= 1;
        const host = e.meta[idx].slice(u8);
        const cap = if (prompt) e.chunk else round_rows;
        const m = plan.metaViews(host, cap);
        var at: usize = 0;
        for (segments) |s| {
            for (s.tokens, 0..) |t, i| {
                m.ids[at + i] = @intCast(t);
                m.pos[at + i] = @intCast(s.p0 + i);
                m.slot[at + i] = @intCast(s.slot);
                m.rows[at + i] = .{ .pos = @intCast(s.p0 + i), .seq = if (use_wide) 0 else @intCast(s.slot) };
            }
            at += s.tokens.len;
        }
        const d = e.scratch;
        const h = host.ptr;
        var queued = false;
        errdefer if (queued) {
            if (e.stream.synchronize()) |_| {
                e.meta_state = .{ .free, .free };
            } else |_| e.meta_state[idx] = if (e.driver.api.hipEventRecord(e.meta_done[idx], e.stream.handle) == 0) .recorded else .unverified;
        };
        if (prompt) {
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.ids), h, rows * 4, e.stream.handle));
            queued = true;
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.pos), h + cap * 4, rows * 4, e.stream.handle));
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.slot), h + cap * 8, rows * 4, e.stream.handle));
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.meta), h + cap * 12, rows * 8, e.stream.handle));
            try check(&e.driver, e.driver.api.hipEventRecord(e.meta_done[idx], e.stream.handle));
            e.meta_state[idx] = .recorded;
            return;
        }
        const n = try attn.buildGroups(m.rows[0..rows], m.groups);
        e.round = .{ .groups = @intCast(n), .verify = n < rows, .distinct_seqs = n == segments.len };
        e.round.chunks, e.round.supers, e.round.max_group = plan.plansFor(m.rows[0..rows], m.groups[0..n]);
        e.round.split = rows * @max(e.round.chunks[0], e.round.chunks[1]) > Scratch.units(e.window);
        if (e.round.split) e.round.subs = try plan.splitRound(m.rows[0..rows], m.groups[0..n], Scratch.units(e.window), &e.round.parts);
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.rmeta), h, Scratch.round_meta_groups + n * 8, e.stream.handle));
        queued = true;
        try check(&e.driver, e.driver.api.hipEventRecord(e.meta_done[idx], e.stream.handle));
        e.meta_state[idx] = .recorded;
    }

    /// QK norms and RoPE into `qn` and layer `li`'s verbatim BF16 pages; a prompt chunk (`at`: its stream) into wide.
    fn qkKv(e: *Engine, li: usize, inv: u64, rows: usize, prompt: bool, at: ?usize) !void {
        const d = e.scratch;
        const ma = d.metaAddrs(prompt);
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li, at != null);
        const cfg = &e.w.config;
        const tables = if (at) |slot| e.kv.promptRow(kind, slot) else e.kv.table(kind);
        const table_ld: c_int = @intCast(if (at != null and kind == .ring) e.kv.plan.wide else e.kv.plan.ld(kind));
        return e.ops.qkKv(e.stream, .{ .q = d.q, .k = d.k, .v = d.v, .meta = ma.meta, .inv = inv, .q_out = d.qn, .tables = tables, .kpool = pool.k, .vpool = pool.v, .qk_scale = cfg.qk_scale_factor, .eps = cfg.rms_norm_eps, .table_ld = table_ld, .wrap = @intCast(pool.wrap), .count = pool.count }, rows);
    }

    /// Prefill (wide ring or per-slot segments) or verbatim BF16 decode/verify and merge over the pages.
    fn attend(e: *Engine, li: usize, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool, slot: usize, qk: ?attn.QkParams) !void {
        const d = e.scratch;
        const s = e.stream.handle;
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li, use_wide);
        const table = e.kv.table(kind);
        const ld = e.kv.plan.ld(kind);
        const window = kv.windowOf(kind);
        const rows32: u32 = @intCast(rows);
        if (prompt) {
            const o_ld: u32 = @intCast(e.attStride(rows, true));
            if (use_wide) {
                const row = e.kv.promptRow(kind, slot);
                const chunk: attn.Chunk = .{ .q = d.qn, .gate = d.g, .out = d.att, .o_ld = o_ld, .table = row, .rows = rows32, .p0 = 0, .p0_dev = d.pos, .window = window };
                return attn.prefill(&e.launcher, pool, chunk, softmax_scale, s);
            }
            var row_off: usize = 0;
            for (segments) |seg| {
                const q_off = @as(u64, row_off) * c.q_width * 2;
                const o_off = @as(u64, row_off) * o_ld * 2;
                const chunk: attn.Chunk = .{ .q = d.qn + q_off, .gate = d.g + q_off, .out = d.att + o_off, .o_ld = o_ld, .table = e.kv.slotRow(kind, seg.slot), .rows = @intCast(seg.tokens.len), .p0 = @intCast(seg.p0), .window = window };
                try attn.prefill(&e.launcher, pool, chunk, softmax_scale, s);
                row_off += seg.tokens.len;
            }
            return;
        }
        const ma = d.metaAddrs(false);
        const k = @backingInt(kind);
        const q_src = if (qk != null) d.q else d.qn;
        const whole: Part = .{ .r0 = 0, .r1 = rows32, .g0 = 0, .g1 = e.round.groups, .max_group = e.round.max_group, .chunks = e.round.chunks, .supers = e.round.supers };
        for (if (e.round.split) e.round.parts[0..e.round.subs] else (&whole)[0..1]) |p| {
            const q = @as(u64, p.r0) * c.q_width * 2;
            const r: attn.Rows = .{ .q = q_src + q, .meta = ma.meta + @as(u64, p.r0) * 8, .tables = table, .table_ld = ld, .rows = p.r1 - p.r0, .window = window, .max_chunks = p.chunks[k], .part_o = d.part_o, .part_ml = d.part_ml };
            const is_verify = p.g1 - p.g0 < p.r1 - p.r0;
            if (is_verify) {
                if (qk) |qp| try attn.verifyForQk(&e.launcher, pool, r, qp, ma.groups + @as(u64, p.g0) * 8, p.g1 - p.g0, p.supers[k], p.max_group, softmax_scale, s) else try attn.verifyFor(&e.launcher, pool, r, ma.groups + @as(u64, p.g0) * 8, p.g1 - p.g0, p.supers[k], p.max_group, softmax_scale, s);
            } else if (qk) |qp| try attn.decodeQk(&e.launcher, pool, r, qp, softmax_scale, s) else try attn.decode(&e.launcher, pool, r, softmax_scale, s);
            try attn.mergeFast(&e.launcher, r, .{ .gate = d.g + q, .out = d.att + q }, s);
        }
    }

    /// Checks the segments: distinct slots, positions inside the window, tokens in the vocabulary, rows in range.
    pub fn validate(e: *const Engine, segments: []const Segment, prompt: bool) !usize {
        if (segments.len == 0) return error.Invalid;
        var rows: usize = 0;
        for (segments, 0..) |s, i| {
            if (s.tokens.len == 0 or s.slot >= e.streams() or s.p0 + s.tokens.len > e.window) return error.Invalid;
            if (s.p0 + s.tokens.len > e.kv.covered(s.slot)) return error.PastLease;
            for (segments[0..i]) |prev| if (prev.slot == s.slot) return error.Invalid;
            for (s.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
            rows += s.tokens.len;
        }
        if (rows > (if (prompt) e.chunk else round_rows)) return error.Invalid;
        if (prompt and segments.len > 1) {
            for (segments) |s| if (!e.fitsRing(s)) return error.Invalid;
        }
        return rows;
    }

    fn graphKey(e: *const Engine, rows: usize, prompt: bool, slot: usize) GraphKey {
        if (prompt) {
            return .{ .rows = @intCast(rows), .groups = 0, .verify_w = 0, .chunks = .{ 0, 0 }, .supers = .{ 0, 0 }, .taps = e.taps != null, .prompt = true, .slot = @intCast(slot), .fused_qk = false };
        }
        const vw: u8 = if (!e.round.verify) 0 else if (e.round.max_group <= 8 and @max(e.round.supers[0], e.round.supers[1]) <= 2) 8 else 16;
        return .{ .rows = @intCast(rows), .groups = @intCast(e.round.groups), .verify_w = vw, .chunks = .{ @intCast(e.round.chunks[0]), @intCast(e.round.chunks[1]) }, .supers = .{ @intCast(e.round.supers[0]), @intCast(e.round.supers[1]) }, .taps = e.taps != null, .prompt = false, .slot = 0, .fused_qk = e.round.distinct_seqs };
    }

    const Capture = struct {
        e: *Engine,
        rows: usize,
        prompt: bool,
        slot: usize,
        fn run(x: Capture) anyerror!void {
            return x.e.forwardLayers(&.{}, x.rows, x.prompt, x.prompt, x.slot);
        }
    };

    /// The 52 lossless W4A16 decoder layers + taps: graph-capturable without splice (wide prompt uses p0_dev/takePlan).
    fn forwardLayers(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool, slot: usize) !void {
        const d = e.scratch;
        const ma = d.metaAddrs(prompt);
        const s = e.stream;
        const cfg = &e.w.config;
        const hidden = c.hidden;
        try e.ops.embedNorm(s, ma.ids, e.w.embed, d.h, rows, cfg.rms_norm_eps);
        try ops.spliceRows(&e.driver, s, d.h, hidden, segments);
        try e.ops.rms(s, d.h, e.w.layers[0].input_norm, d.x, rows, hidden, cfg.rms_norm_eps);
        for (e.w.layers, 0..) |l, li| {
            if (prompt) {
                try e.projectPrompt(d.x, &.{ l.q, l.k, l.v, l.gate }, &.{ d.q, d.k, d.v, d.g }, hidden, rows, .bf16);
            } else {
                try e.projectDecode(d.x, &.{ l.q, l.k, l.v, l.gate }, &.{ d.q, d.k, d.v, d.g }, hidden, rows, .bf16);
            }
            const inv = if (l.sliding) e.w.inv else 0;
            const qk: ?attn.QkParams = if (!prompt and !e.round.split and e.round.distinct_seqs) .{ .k = d.k, .v = d.v, .inv = inv, .qk_scale = cfg.qk_scale_factor, .eps = cfg.rms_norm_eps } else null;
            if (qk == null) try e.qkKv(li, inv, rows, prompt, if (use_wide) slot else null);
            try e.attend(li, segments, rows, prompt, use_wide, slot, qk);
            const next = if (li + 1 < c.layers) e.w.layers[li + 1].input_norm else e.w.final_norm;
            if (prompt) {
                const o_ld = e.attStride(rows, true);
                try e.projectAddPrompt(d.att, o_ld, l.o, c.q_width, rows, l.post_attn_norm, l.pre_ffn_norm);
                try e.projectPrompt(d.x, &.{ l.mlp_gate, l.mlp_up }, &.{ d.act, d.act }, hidden, rows, .swiglu);
                try e.projectAddPrompt(d.act, c.intermediate, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next);
            } else {
                try e.projectAddDecode(d.att, l.o, c.q_width, rows, l.post_attn_norm, l.pre_ffn_norm);
                try e.projectDecode(d.x, &.{ l.mlp_gate, l.mlp_up }, &.{ d.act, d.act }, hidden, rows, .swiglu);
                try e.projectAddDecode(d.act, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next);
            }
            if (e.taps) |t| if (std.mem.indexOfScalar(u32, t.layers, @intCast(li)) != null) {
                if (t.takePlan != null and (!prompt or segments.len <= 1)) {
                    try t.takePlan.?(t.ctx, @intCast(li), d.h, ma.pos, ma.slot, rows, s);
                } else {
                    try t.take(t.ctx, @intCast(li), d.h, segments, s);
                }
            };
        }
    }

    /// Lossless W4A16 FP32 output projection + output_multiplier/softcap + optional FP32 greedy argmax.
    fn forwardHead(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, heads: usize, argmax: bool) !void {
        if (heads == 0) return;
        const d = e.scratch;
        const s = e.stream;
        const cfg = &e.w.config;
        const hidden = c.hidden;
        const head_part = [_]hip.nvfp4_wmma.Part{e.w.head.part(d.logits)};
        var src = d.x + (rows - heads) * hidden * 2;
        if (prompt and segments.len > 1) {
            var end: usize = 0;
            for (segments, 0..) |seg, i| {
                end += seg.tokens.len;
                try check(&e.driver, e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(d.o + i * hidden * 2), @ptrFromInt(d.x + (end - 1) * hidden * 2), hidden * 2, s.handle));
            }
            src = d.o;
        }
        try e.launcher.nvfp4_wmma.go(&e.driver, src, hidden, heads, hidden, &head_part, .f32, s.handle);
        try e.ops.softcap(s, d.logits, heads * c.vocab, cfg.output_multiplier, cfg.final_logit_softcapping);
        if (argmax) try e.ops.argmaxF32(s, d.logits, heads, c.vocab, e.drawer.argmaxAt());
    }

    fn runGraph(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, slot: usize) !void {
        const entry = try e.graphs.find(e.graphKey(rows, prompt, slot));
        e.graphs.rounds += 1;
        const min_hits: u32 = if (prompt or e.calibrating) 1 else 3;
        switch (entry.state) {
            .ready => {
                try entry.exec.?.launchOn(e.stream);
                e.graphs.replayed += 1;
            },
            .seen => {
                if (entry.hits < min_hits) {
                    try e.forwardLayers(segments, rows, prompt, prompt, slot);
                } else {
                    try e.stream.synchronize();
                    e.meta_state = .{ .free, .free };
                    if (try Graphs.record(e.stream, Capture{ .e = e, .rows = rows, .prompt = prompt, .slot = slot }, Capture.run)) |rec| {
                        if (e.graphs.keep(entry, rec.graph, e.stream, {})) {
                            try entry.exec.?.launchOn(e.stream);
                        } else |_| try e.forwardLayers(segments, rows, prompt, prompt, slot);
                    } else {
                        entry.state = .failed;
                        try e.forwardLayers(segments, rows, prompt, prompt, slot);
                    }
                }
            },
            .failed => try e.forwardLayers(segments, rows, prompt, prompt, slot),
        }
    }

    /// Decoder forward over segments: K/V written; logits [heads, vocab] of the last rows (or one per prompt seg).
    pub fn forward(e: *Engine, segments: []const Segment, prompt: bool, heads: usize) !?u64 {
        return e.forwardWithArgmax(segments, prompt, heads, false);
    }

    /// Like `forward`, launching `lm_head` + optional greedy `argmaxRows` eagerly after the graphed 52-layer body.
    pub fn forwardWithArgmax(e: *Engine, segments: []const Segment, prompt: bool, heads: usize, argmax: bool) !?u64 {
        const rows = try e.validate(segments, prompt);
        if (heads > rows or heads > round_rows) return error.Invalid;
        if (prompt and segments.len > 1 and heads != 0 and heads != segments.len) return error.Invalid;
        const do_argmax = heads > 0 and argmax;
        const use_wide = prompt and segments.len == 1 and !e.fitsRing(segments[0]);
        try e.uploadMeta(segments, rows, prompt, use_wide);
        const graph_ok = e.graphs_on and !ops.hasSplice(segments) and (e.taps == null or e.taps.?.takePlan != null);
        if (prompt) {
            if (use_wide) {
                const seg = segments[0];
                try e.kv.stage(e.stream, seg.slot, seg.p0);
                errdefer {
                    e.kv.wide_slot = null;
                    e.kv.wide_dirty = false;
                }
                if (graph_ok and rows == e.chunk) try e.runGraph(segments, rows, true, seg.slot) else try e.forwardLayers(segments, rows, true, true, seg.slot);
                try e.forwardHead(segments, rows, true, heads, do_argmax);
                e.kv.markWide(seg.slot, seg.p0 + rows);
            } else {
                try e.kv.flushWide(e.stream);
                for (segments) |seg| if (e.kv.wide_slot == seg.slot) {
                    e.kv.wide_slot = null;
                };
                try e.forwardLayers(segments, rows, true, false, 0);
                try e.forwardHead(segments, rows, true, heads, do_argmax);
            }
        } else {
            try e.kv.flushWide(e.stream);
            for (segments) |seg| if (e.kv.wide_slot == seg.slot) {
                e.kv.wide_slot = null;
            };
            if (graph_ok and !e.round.split) try e.runGraph(segments, rows, false, 0) else try e.forwardLayers(segments, rows, false, false, 0);
            try e.forwardHead(segments, rows, false, heads, do_argmax);
        }
        return if (heads == 0) null else e.scratch.logits;
    }
};

/// Checks whether the 104-WG r16 and 52-WG r32 fused post-add tails stay co-resident on this device's CUs.
fn tailOccupancy(r: *const hip.Runtime, ctx: *const hip.Context, o: *const ops.Ops) struct { bool, bool } {
    const mp: i64 = ctx.attribute(.multiprocessor_count) catch return .{ false, false };
    var b16: c_int = 0;
    const r16_grid = (ops.tail_width / 16 + 3) / 4; // 104
    const r16_ok = r.api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&b16, o.tail_fns[0].handle, 128, 0) == 0 and mp * b16 >= r16_grid;
    var b32: c_int = 0;
    const r32_grid = (ops.tail_width / 16 + 7) / 8; // 52
    const r32_ok = r.api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&b32, o.tail_fns[1].handle, ops.threads, 0) == 0 and mp * b32 >= r32_grid;
    return .{ r16_ok, r32_ok };
}

/// The prompt cache's pinned host bytes when --prompt-cache-gib is not given.
const default_cache: usize = 8 << 30;

/// The bytes --prompt-cache-gib asks for (null: not given).
pub fn cacheAsked(gib: ?f64) !?usize {
    const g = gib orelse return null;
    if (!std.math.isFinite(g) or g < 0 or g >= 1 << 32) return error.BadCacheBudget;
    return @intFromFloat(g * (1 << 30));
}

const GraphKey = struct { rows: u16, groups: u16, verify_w: u8, chunks: [2]u16, supers: [2]u16, taps: bool, prompt: bool, slot: u16, fused_qk: bool };
pub const graph_cache_cap: usize = 256;
pub const Graphs = hip.graph_cache.Cache(GraphKey, void);
pub fn initGraphs(a: Allocator) Graphs {
    return Graphs.initWithCap(a, graph_cache_cap);
}

const softmax_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ops.head_dim)));

fn check(r: *const hip.Runtime, res: hip.abi.Result) !void {
    if (res != 0) {
        if (!@import("builtin").is_test) std.log.err("muse_glimmer hip: {s}", .{r.errorName(res)});
        return error.HipFailed;
    }
}

test "muse_glimmer hip: the prompt cache budget is finite and nonnegative" {
    try std.testing.expectEqual(@as(?usize, null), try cacheAsked(null));
    try std.testing.expectEqual(@as(?usize, 0), try cacheAsked(0));
    try std.testing.expectEqual(@as(?usize, 3 << 29), try cacheAsked(1.5));
    for ([_]f64{ -1, std.math.nan(f64), std.math.inf(f64), 1 << 32 }) |g| try std.testing.expectError(error.BadCacheBudget, cacheAsked(g));
}

test "muse_glimmer hip: graph cache capacity is 256 while shared default stays 64" {
    var def = hip.graph_cache.Cache(u32, void).init(std.testing.allocator);
    defer def.deinit();
    try std.testing.expectEqual(@as(usize, 64), def.max_entries);
    var mg = initGraphs(std.testing.allocator);
    defer mg.deinit();
    try std.testing.expectEqual(@as(usize, 256), mg.max_entries);
}
