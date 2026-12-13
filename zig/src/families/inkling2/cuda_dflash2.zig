//! CUDA DFlash2: validated load, target-tap absorption and held blocks (block_size <= 16, layers <= 8).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("loop_engine.zig");
const target_ops = @import("ops.zig");
const cfg = @import("cuda_dflash2_config.zig");
const weights = @import("cuda_dflash2_weights.zig");
const ops = @import("cuda_dflash2_ops.zig");
const sys = @import("sys");
const round_costs = @import("cuda_round_costs.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
/// Inkling 2 Mini's served acceptance by depth (c2/c3 price logs); first 7 match block=8, tail extends to block=16.
const draft_prior = [_]f64{ 0.60, 0.65, 0.62, 0.60, 0.57, 0.54, 0.50, 0.47, 0.44, 0.41, 0.39, 0.37, 0.35, 0.33, 0.31 };
fn nowMs() f64 {
    var ts: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}
const absorb_rows = 256;
/// Rows of a round's streams whose taps are not back to back: gathered for one sweep up to this many.
const gather_rows = 64;
pub const max_chunks = (cfg.window_size + cfg.max_block_size + 127) / 128;

const scratch_fields = [_][]const u8{
    "ids",  "resid", "x",  "xc",   "dyn", "q_raw", "k_raw",  "v_raw", "q",    "kb",  "vb",  "part",
    "attn", "y",     "yc", "gate", "up",  "act",   "logits", "hid",   "tval", "tid", "seq", "fcx",
    "hctx", "ck",    "cv", "gx",
};

pub fn scratchSizesFor(block: usize) [scratch_fields.len]usize {
    const n = block;
    const d = n - 1;
    const a = absorb_rows;
    const bf = 2;
    return .{
        n * 4,
        n * cfg.hidden * 4,
        n * cfg.hidden * bf,
        n * cfg.hidden * bf,
        n * cfg.dyn_width * bf,
        n * cfg.query_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.query_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.q_heads * max_chunks * 132 * 4,
        n * cfg.query_width * bf,
        n * cfg.hidden * bf,
        n * cfg.hidden * bf,
        n * cfg.intermediate * bf,
        n * cfg.intermediate * bf,
        n * cfg.intermediate * bf,
        d * cfg.padded_vocab * bf,
        d * cfg.rank * bf,
        d * cfg.top_k * 4,
        d * cfg.top_k * 4,
        n * 4,
        a * cfg.hidden * bf,
        a * cfg.hidden * bf,
        a * cfg.kv_width * bf,
        a * cfg.kv_width * bf,
        gather_rows * cfg.taps_n * cfg.hidden * bf,
    };
}

pub fn scratchSizes() [scratch_fields.len]usize {
    return scratchSizesFor(cfg.block_size);
}

pub fn scratchBytesFor(block: usize) u64 {
    var total: u64 = 0;
    for (scratchSizesFor(block)) |size| total += size;
    return total;
}

pub fn scratchBytes() u64 {
    return scratchBytesFor(cfg.block_size);
}

pub fn streamBytesFor(n_layers: usize) u64 {
    return @as(u64, n_layers) * 2 * cfg.ring_size * cfg.kv_width * 2;
}

pub fn streamBytes() u64 {
    return streamBytesFor(cfg.layers_n);
}

pub const Scratch = struct {
    ids: cuda.DeviceBuffer,
    resid: cuda.DeviceBuffer,
    x: cuda.DeviceBuffer,
    xc: cuda.DeviceBuffer,
    dyn: cuda.DeviceBuffer,
    q_raw: cuda.DeviceBuffer,
    k_raw: cuda.DeviceBuffer,
    v_raw: cuda.DeviceBuffer,
    q: cuda.DeviceBuffer,
    kb: cuda.DeviceBuffer,
    vb: cuda.DeviceBuffer,
    part: cuda.DeviceBuffer,
    attn: cuda.DeviceBuffer,
    y: cuda.DeviceBuffer,
    yc: cuda.DeviceBuffer,
    gate: cuda.DeviceBuffer,
    up: cuda.DeviceBuffer,
    act: cuda.DeviceBuffer,
    logits: cuda.DeviceBuffer,
    hid: cuda.DeviceBuffer,
    tval: cuda.DeviceBuffer,
    tid: cuda.DeviceBuffer,
    seq: cuda.DeviceBuffer,
    fcx: cuda.DeviceBuffer,
    hctx: cuda.DeviceBuffer,
    ck: cuda.DeviceBuffer,
    cv: cuda.DeviceBuffer,
    gx: cuda.DeviceBuffer,

    pub fn init(d: *const cuda.Driver, block: usize) !Scratch {
        @setEvalBranchQuota(10_000);
        const sizes = scratchSizesFor(block);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| if (i < made) @field(s, name).free();
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            @field(s, name) = try cuda.DeviceBuffer.alloc(d, sizes[i]);
            made += 1;
        }
        return s;
    }

    pub fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| @field(s, name).free();
        s.* = undefined;
    }
};

pub const Lane = struct {
    k: [cfg.max_layers]cuda.DeviceBuffer = undefined,
    v: [cfg.max_layers]cuda.DeviceBuffer = undefined,
    n_layers: usize = cfg.layers_n,
    from: u64 = 0,
    end: u64 = 0,
    held: [cfg.max_block_size - 1]u32 = @splat(0),
    held_len: u32 = 0,

    pub fn init(d: *const cuda.Driver, stream: cuda.Stream, n_layers: usize) !Lane {
        var l: Lane = .{ .n_layers = n_layers };
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].free();
            l.v[i].free();
        };
        for (0..n_layers) |i| {
            l.k[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.k[i].free();
            l.v[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.v[i].free();
            made += 1;
        }
        errdefer cuda.completion.drain(d, stream, "DFlash2 context initialization did not drain");
        for (l.k[0..n_layers], l.v[0..n_layers]) |key, value| {
            try key.fill8(0, stream.handle);
            try value.fill8(0, stream.handle);
        }
        return l;
    }

    pub fn deinit(l: *Lane) void {
        for (0..l.n_layers) |i| {
            l.k[i].free();
            l.v[i].free();
        }
        l.* = undefined;
    }

    fn reset(l: *Lane) void {
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
    }
};

pub const Opened = struct {
    drafter: dr.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
    prepare: ?struct { ctx: *anyopaque, run: *const fn (*anyopaque) anyerror!dr.Facts, bytes: usize } = null,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const engine.Model,
    target_kernels: *const engine.Kernels,
    s: cuda.Stream,
    config: cfg.Config,
    loaded: weights.Weights,
    kernels: ops.Kernels,
    scratch: Scratch,
    contexts: std.AutoHashMapUnmanaged(*Stream, usize) = .empty,
    lanes: [engine.max_slots]?Lane = @splat(null),
    used: [engine.max_slots]bool = @splat(false),
    reserved: usize = 0,
    step_ms: f64 = 0,
    io: std.Io,
    shared: [round_costs.widths.len]lanes.config.Cost = undefined, // the target's verify forwards by total rows
    n_shared: usize = 0, // none timed: shared rounds decode plain
    hold: [1]lanes.hold_price.HoldCost = undefined, // one stream's block pass, sync and download: holds run serial
    lone: [cfg.max_block_size]lanes.config.Cost = undefined, // a lone round's verify forward by rows (one slot)
    n_lone: usize = 0,

    pub fn initForTarget(
        gpa: std.mem.Allocator,
        io: std.Io,
        target: *const engine.Model,
        target_kernels: *const engine.Kernels,
        s: cuda.Stream,
        target_dir: ?[]const u8,
        dir: []const u8,
    ) !*Drafter {
        var diag: core.draft_metadata.Diagnostic = .{};
        const c = cfg.readConfigForTarget(gpa, io, target_dir, dir, &target.w.c, &diag) catch |err| {
            if (diag.len > 0) std.log.err("inkling2 CUDA DFlash2 metadata refused ({s}): {s}", .{ @errorName(err), diag.text() });
            return err;
        };
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        defer ck.release();
        var loaded = try weights.Weights.load(target.d, &ck, c.layers);
        errdefer loaded.deinit();
        var kernels = try ops.Kernels.load(target.d);
        errdefer kernels.unload();
        var scratch = try Scratch.init(target.d, c.block);
        errdefer scratch.deinit();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .target = target, .target_kernels = target_kernels, .s = s, .config = c, .loaded = loaded, .kernels = kernels, .scratch = scratch, .io = io };
        errdefer d.contexts.deinit(gpa);
        try d.reserve(1);
        errdefer for (&d.lanes) |*lane| if (lane.*) |*l| l.deinit();
        try @import("cuda_pack.zig").callPaused(Drafter.warm, .{d});
        try @import("cuda_pack.zig").callPaused(Drafter.priceLone, .{d});
        std.log.info("inkling2 CUDA DFlash2: loaded {s} (layers={d}, block={d}, top_k={d}, block_ms={d:.2})", .{ dir, c.layers, c.block, c.top_k, d.step_ms * @as(f64, @floatFromInt(c.block - 1)) });
        return d;
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *const engine.Model, target_kernels: *const engine.Kernels, s: cuda.Stream, dir: []const u8) !*Drafter {
        return initForTarget(gpa, io, target, target_kernels, s, null, dir);
    }

    pub fn deinit(d: *Drafter) void {
        d.s.synchronize() catch {};
        for (&d.lanes) |*lane| if (lane.*) |*l| l.deinit();
        d.contexts.deinit(d.gpa);
        d.scratch.deinit();
        d.kernels.unload();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn reserve(d: *Drafter, streams: u32) !void {
        if (streams > engine.max_slots) return error.DraftStreamCapacity;
        while (d.reserved < streams) {
            const i = d.reserved;
            d.lanes[i] = try Lane.init(d.target.d, d.s, d.config.layers);
            d.reserved += 1;
        }
        if (streams >= 2 and d.n_shared == 0) try @import("cuda_pack.zig").callPaused(Drafter.price, .{ d, streams });
    }

    /// Shared rounds' prices once the target holds `streams` slots: its verify forwards and one held block.
    fn price(d: *Drafter, streams: u32) !void {
        const n = try round_costs.time(@constCast(d.target), d.target_kernels, d.s, d.io, streams, d.config.block, &d.shared);
        const near = try d.holdMs(1, 0);
        const full = try d.holdMs(1, cfg.window_size - 1); // the whole sliding window behind the block
        const two = try d.holdMs(2, cfg.window_size - 1);
        d.hold = .{.{ .streams = 1, .depth = d.config.block - 1, .ms = full }};
        d.n_shared = n;
        std.log.info("inkling2 CUDA DFlash2: a held block {d:.2} ms at position 0, {d:.2} at a full window; two {d:.2}", .{ near, full, two });
    }

    /// A lone round's verify forward by rows 1 .. block on one slot: the depth rule prices lone depths from it.
    fn priceLone(d: *Drafter) !void {
        var timed: [round_costs.widths.len]lanes.config.Cost = undefined;
        const n = try round_costs.time(@constCast(d.target), d.target_kernels, d.s, d.io, 1, d.config.block, &timed);
        d.n_lone = round_costs.chainCosts(timed[0..n], round_costs.slotRows(d.config.block, d.target.context), &d.lone);
    }

    /// `k` serial held blocks at `anchor` as `holdFn` runs them (block, sync, download each), fastest of three.
    fn holdMs(d: *Drafter, k: usize, anchor: u64) !f64 {
        defer for (d.lanes[0..k]) |*l| l.*.?.reset();
        const block = d.config.block;
        var best = std.math.inf(f64);
        for (0..4) |run| {
            const started = nowMs();
            for (d.lanes[0..k]) |*l| {
                try d.encodeBlock(&l.*.?, 2, anchor);
                try d.s.synchronize();
                var seq: [cfg.max_block_size]u32 = undefined;
                try d.scratch.seq.download(0, std.mem.sliceAsBytes(seq[0..block]));
            }
            if (run > 0) best = @min(best, nowMs() - started);
        }
        return best;
    }

    pub fn opened(d: *Drafter) Opened {
        return .{ .drafter = d.drafter(), .ctx = d, .close = closeOpened, .reserve = reserveOpened };
    }

    fn closeOpened(ptr: *anyopaque) void {
        const d: *Drafter = @ptrCast(@alignCast(ptr));
        const target = @constCast(d.target);
        d.deinit();
        target.clearDFlashTaps();
    }

    fn reserveOpened(ptr: *anyopaque, streams: u32) !void {
        const d: *Drafter = @ptrCast(@alignCast(ptr));
        try d.reserve(streams);
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &engine.tap_layers;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        // shared rounds draft only where the target's timed rows and one serial block a held stream pay; untimed: plain
        const timed = d.n_shared > 0;
        const depth = d.config.block - 1;
        return .{ .fixed_block = true, .zero_streams = true, .limit_shared_drafts = true, .depth = depth, .step_ms = d.step_ms, .prior = draft_prior[0..depth], .plain_guard = false, .shared_heads = timed, .copy_first = true, .stream_bytes = @intCast(streamBytesFor(d.config.layers)), .window_costs = d.lone[0..d.n_lone], .shared_costs = d.shared[0..d.n_shared], .hold_costs = if (timed) &d.hold else &.{} };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.contexts.contains(stream)) return error.DraftStreamOpen;
        for (d.used[0..d.reserved], 0..) |used, i| if (!used) {
            d.lanes[i].?.reset();
            d.used[i] = true;
            d.contexts.put(d.gpa, stream, i) catch |err| {
                d.used[i] = false;
                return err;
            };
            return;
        };
        return error.DraftStreamCapacity;
    }

    fn laneFor(d: *Drafter, stream: *Stream) !*Lane {
        const i = d.contexts.get(stream) orelse return error.DraftStreamUnknown;
        if (i >= d.reserved or !d.used[i]) return error.DraftStreamUnknown;
        return &d.lanes[i].?;
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        d.s.synchronize() catch {};
        if (d.contexts.fetchRemove(stream)) |entry| {
            d.lanes[entry.value].?.reset();
            d.used[entry.value] = false;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |stream, tokens| {
            const lane = try d.laneFor(stream);
            if (tokens.len > lane.held_len) return error.DraftHeldFewer;
            @memcpy(tokens, lane.held[0..tokens.len]);
        }
    }

    fn linear(d: *Drafter, weight: u64, x: u64, out: u64, rows: usize, j: usize, width: usize) !void {
        try target_ops.rowdot(&d.target_kernels.glue, d.s, x, weight, out, rows, j, width, true, false);
    }

    /// Rows of one stream's lane at `start`, read from the target's taps at `src`; runs of them share one pass.
    const Piece = struct { lane: *Lane, src: u64, start: u64, rows: usize };
    const Run = struct { pieces: [absorb_rows]Piece = undefined, n: usize = 0, rows: usize = 0, contiguous: bool = true };

    /// One weight sweep for a run of pieces, in place when back to back, else gathered; each piece's k/v to its ring.
    fn absorbRun(d: *Drafter, run: *Run, row_bytes: usize) !void {
        if (run.n == 0) return;
        defer run.* = .{};
        const s = &d.scratch;
        const rows = run.rows;
        var src = run.pieces[0].src;
        if (!run.contiguous) {
            var at: usize = 0;
            for (run.pieces[0..run.n]) |p| {
                try d.target.copy(d.s, s.gx.ptr + at * row_bytes, p.src, p.rows * row_bytes);
                at += p.rows;
            }
            src = s.gx.ptr;
        }
        try d.linear(d.loaded.fc, src, s.fcx.ptr, rows, cfg.hidden, 4 * cfg.hidden);
        try ops.norm16(&d.kernels, d.s, s.fcx.ptr, d.loaded.hidden_norm, s.hctx.ptr, rows, &d.config);
        for (d.loaded.activeLayers(), 0..) |layer, i| {
            try d.linear(layer.k_proj, s.hctx.ptr, s.ck.ptr, rows, cfg.kv_width, cfg.hidden);
            try d.linear(layer.v_proj, s.hctx.ptr, s.cv.ptr, rows, cfg.kv_width, cfg.hidden);
            var at: usize = 0;
            for (run.pieces[0..run.n]) |p| {
                const off = at * cfg.kv_width * 2;
                try ops.ctxKv(&d.kernels, d.s, s.ck.ptr + off, s.cv.ptr + off, layer.k_norm, p.lane.k[i].ptr, p.lane.v[i].ptr, p.rows, p.start, &d.config);
                at += p.rows;
            }
        }
    }

    /// Joins `p` to the run while scratch holds it (back to back: absorb_rows, gathered: gather_rows), else sweeps.
    fn addPiece(d: *Drafter, run: *Run, p: Piece, row_bytes: usize) !void {
        const next = run.n == 0 or (run.contiguous and run.pieces[run.n - 1].src + run.pieces[run.n - 1].rows * row_bytes == p.src);
        const cap: usize = if (next) absorb_rows else gather_rows;
        if (run.n > 0 and run.rows + p.rows > cap) return d.restart(run, p, row_bytes);
        run.pieces[run.n] = p;
        run.n += 1;
        run.rows += p.rows;
        run.contiguous = next;
    }

    fn restart(d: *Drafter, run: *Run, p: Piece, row_bytes: usize) !void {
        try d.absorbRun(run, row_bytes);
        run.pieces[0] = p;
        run.n = 1;
        run.rows = p.rows;
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        var run: Run = .{};
        const row_bytes = cfg.taps_n * cfg.hidden * 2;
        // a refused item leaves the items before it absorbed, as when each item swept alone
        d.planAbsorb(items, &run) catch |err| {
            d.absorbRun(&run, row_bytes) catch {};
            return err;
        };
        try d.absorbRun(&run, row_bytes);
    }

    fn planAbsorb(d: *Drafter, items: []const dr.Absorb, run: *Run) !void {
        const row_bytes = cfg.taps_n * cfg.hidden * 2;
        const keep_window: u64 = cfg.window_size + d.config.block;
        for (items) |item| {
            const lane = try d.laneFor(item.stream);
            const f = item.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
            if (item.rows != null) return error.TreesNotBuilt;
            if (f.rows == 0 or f.rows > 1048576) return error.DraftFeaturesUnsupported;
            if (item.start < lane.end) return error.DraftContextGap;
            if (item.start > lane.end) lane.from = item.start;
            const end = std.math.add(u64, item.start, f.rows) catch return error.DraftFeaturesUnsupported;
            const keep_from = if (item.prompt) @max(item.start, item.stream.prompt_len -| keep_window) else item.start;
            if (keep_from > lane.from and keep_from > lane.end) lane.from = keep_from;
            var position = keep_from;
            while (position < end) {
                const rows: usize = @intCast(@min(absorb_rows, end - position));
                const offset = f.offset + @as(usize, @intCast(position - item.start)) * row_bytes;
                if (offset > std.math.maxInt(u64) - f.buffer) return error.DraftFeaturesUnsupported;
                try d.addPiece(run, .{ .lane = lane, .src = f.buffer + offset, .start = position, .rows = rows }, row_bytes);
                position += rows;
            }
            lane.end = end;
            lane.held_len = 0;
        }
    }

    fn encodeBlock(d: *Drafter, lane: *Lane, pending: u32, anchor: u64) !void {
        const block = d.config.block;
        if (anchor > std.math.maxInt(u32) - block or lane.from > anchor) return error.DraftContextGap;
        const s = &d.scratch;
        var ids: [cfg.max_block_size]u32 = @splat(d.config.mask);
        ids[0] = pending;
        try s.ids.uploadAsync(0, std.mem.sliceAsBytes(ids[0..block]), d.s.handle);
        try s.seq.uploadAsync(0, std.mem.asBytes(&pending), d.s.handle);
        try ops.embed(&d.kernels, d.s, s.ids.ptr, d.target.w.embed, d.target.w.embed_norm, s.resid.ptr, block, true, &d.config);
        const lo = @max(lane.from, (anchor + 1) -| cfg.window_size);
        const retained: u32 = @intCast(anchor - lo);
        const keys = retained + block;
        const a: ops.AttendArgs = .{
            .rows = block,
            .anchor = @intCast(anchor),
            .from = @intCast(lane.from),
            .lo = @intCast(lo),
            .retained = retained,
            .keys = keys,
            .window = cfg.window_size,
            .ring = cfg.ring_size,
            .chunks = try ops.chunks(keys),
            .scale = 1.0 / @sqrt(128.0),
        };
        for (d.loaded.activeLayers(), 0..) |layer, i| {
            try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, layer.in_norm, s.x.ptr, block, i > 0, &d.config);
            try d.linear(layer.attn_conv.proj, s.x.ptr, s.dyn.ptr, block, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, d.s, s.x.ptr, s.dyn.ptr, layer.attn_conv.base, s.xc.ptr, block, 0, block);
            try d.linear(layer.q_proj, s.xc.ptr, s.q_raw.ptr, block, cfg.query_width, cfg.hidden);
            try d.linear(layer.k_proj, s.xc.ptr, s.k_raw.ptr, block, cfg.kv_width, cfg.hidden);
            try d.linear(layer.v_proj, s.xc.ptr, s.v_raw.ptr, block, cfg.kv_width, cfg.hidden);
            try ops.blockQkv(&d.kernels, d.s, s.q_raw.ptr, s.k_raw.ptr, s.v_raw.ptr, layer.q_norm, layer.k_norm, s.q.ptr, s.kb.ptr, s.vb.ptr, anchor, &d.config);
            try ops.attend(&d.kernels, d.s, s.q.ptr, s.kb.ptr, s.vb.ptr, lane.k[i].ptr, lane.v[i].ptr, s.part.ptr, s.attn.ptr, a, block);
            try d.linear(layer.o_proj, s.attn.ptr, s.y.ptr, block, cfg.hidden, cfg.query_width);
            try ops.conv(&d.kernels, d.s, s.y.ptr, s.dyn.ptr, layer.attn_conv.base, s.yc.ptr, block, 1, block);
            try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, layer.post_norm, s.x.ptr, block, true, &d.config);
            try d.linear(layer.mlp_conv.proj, s.x.ptr, s.dyn.ptr, block, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, d.s, s.x.ptr, s.dyn.ptr, layer.mlp_conv.base, s.xc.ptr, block, 0, block);
            try d.linear(layer.gate_proj, s.xc.ptr, s.gate.ptr, block, cfg.intermediate, cfg.hidden);
            try d.linear(layer.up_proj, s.xc.ptr, s.up.ptr, block, cfg.intermediate, cfg.hidden);
            try ops.silu(&d.kernels, d.s, s.gate.ptr, s.up.ptr, s.act.ptr, @as(usize, block) * cfg.intermediate, block);
            try d.linear(layer.down_proj, s.act.ptr, s.y.ptr, block, cfg.hidden, cfg.intermediate);
            try ops.conv(&d.kernels, d.s, s.y.ptr, s.dyn.ptr, layer.mlp_conv.base, s.yc.ptr, block, 1, block);
        }
        try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, d.loaded.norm, s.x.ptr, block, true, &d.config);
        const draft_rows = block - 1;
        const x_draft = s.x.ptr + cfg.hidden * 2;
        try d.linear(d.target.w.unembed, x_draft, s.logits.ptr, draft_rows, cfg.padded_vocab, cfg.hidden);
        try d.linear(d.loaded.hidden_proj, x_draft, s.hid.ptr, draft_rows, cfg.rank, cfg.hidden);
        try ops.topk(&d.kernels, d.s, s.logits.ptr, s.tval.ptr, s.tid.ptr, draft_rows, block);
        try ops.walk(&d.kernels, d.s, s.tval.ptr, s.tid.ptr, s.hid.ptr, d.loaded.pred_cb, d.loaded.succ_cb, s.seq.ptr, &d.config);
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        const block = d.config.block;
        for (items) |item| {
            const lane = try d.laneFor(item.stream);
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            const anchor = item.position - 1;
            if (lane.end != anchor) return error.DraftContextGap;
            if (item.pending >= cfg.valid_vocab) return error.DraftToken;
            const depth: usize = @min(item.depth, block - 1);
            try d.encodeBlock(lane, item.pending, anchor);
            try d.s.synchronize();
            var seq: [cfg.max_block_size]u32 = undefined;
            try d.scratch.seq.download(0, std.mem.sliceAsBytes(seq[0..block]));
            for (seq[1..][0..depth]) |token| if (token >= cfg.valid_vocab) return error.DraftNonfinite;
            @memcpy(lane.held[0..depth], seq[1..][0..depth]);
            lane.held_len = @intCast(depth);
        }
    }

    fn warm(d: *Drafter) !void {
        const lane = &d.lanes[0].?;
        var elapsed: f64 = 0;
        for (0..3) |run| {
            const started = nowMs();
            try d.encodeBlock(lane, 2, 0);
            try d.s.synchronize();
            if (run == 2) elapsed = nowMs() - started;
        }
        d.step_ms = elapsed / @as(f64, @floatFromInt(d.config.block - 1));
    }
};

/// Entry point used by cuda_native.openDrafter after the real target model and stream exist.
pub fn openForTarget(gpa: std.mem.Allocator, io: std.Io, target: *const engine.Model, target_kernels: *const engine.Kernels, s: cuda.Stream, target_dir: []const u8, dir: []const u8) !Opened {
    const d = try Drafter.initForTarget(gpa, io, target, target_kernels, s, target_dir, dir);
    return d.opened();
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, target: *const engine.Model, target_kernels: *const engine.Kernels, s: cuda.Stream, dir: []const u8) !Opened {
    const d = try Drafter.init(gpa, io, target, target_kernels, s, dir);
    return d.opened();
}

test {
    _ = @import("cuda_dflash2_test.zig");
}
