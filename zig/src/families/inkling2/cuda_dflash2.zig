//! CUDA DFlash2: validated load, target-tap absorption and held eight-row blocks.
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
/// Inkling 2 Mini's served acceptance by depth (c2/c3 price logs); a higher guess priced c3 drafts that lost.
const draft_prior = [_]f64{ 0.60, 0.65, 0.62, 0.60, 0.57, 0.54, 0.50 };
fn nowMs() f64 {
    var ts: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}
const absorb_rows = 256;
const max_chunks = (cfg.window_size + cfg.block_size + 127) / 128;

const scratch_fields = [_][]const u8{
    "ids",  "resid", "x",  "xc",   "dyn", "q_raw", "k_raw",  "v_raw", "q",    "kb",  "vb",  "part",
    "attn", "y",     "yc", "gate", "up",  "act",   "logits", "hid",   "tval", "tid", "seq", "fcx",
    "hctx", "ck",    "cv",
};

fn scratchSizes() [scratch_fields.len]usize {
    const n = cfg.block_size;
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
    };
}

pub fn scratchBytes() u64 {
    var total: u64 = 0;
    for (scratchSizes()) |size| total += size;
    return total;
}

pub fn streamBytes() u64 {
    return cfg.layers_n * 2 * cfg.ring_size * cfg.kv_width * 2;
}

const Scratch = struct {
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

    fn init(d: *const cuda.Driver) !Scratch {
        @setEvalBranchQuota(10_000);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| if (i < made) @field(s, name).free();
        inline for (@typeInfo(Scratch).@"struct".field_names, scratchSizes()) |name, size| {
            @field(s, name) = try cuda.DeviceBuffer.alloc(d, size);
            made += 1;
        }
        return s;
    }

    fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| @field(s, name).free();
        s.* = undefined;
    }
};

const Lane = struct {
    k: [cfg.layers_n]cuda.DeviceBuffer,
    v: [cfg.layers_n]cuda.DeviceBuffer,
    from: u64 = 0,
    end: u64 = 0,
    held: [cfg.block_size - 1]u32 = @splat(0),
    held_len: u32 = 0,

    fn init(d: *const cuda.Driver, stream: cuda.Stream) !Lane {
        var l: Lane = undefined;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].free();
            l.v[i].free();
        };
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
        for (0..cfg.layers_n) |i| {
            l.k[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.k[i].free();
            l.v[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.v[i].free();
            made += 1;
        }
        errdefer cuda.completion.drain(d, stream, "DFlash2 context initialization did not drain");
        for (l.k, l.v) |key, value| {
            try key.fill8(0, stream.handle);
            try value.fill8(0, stream.handle);
        }
        return l;
    }

    fn deinit(l: *Lane) void {
        for (0..cfg.layers_n) |i| {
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

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *const engine.Model, target_kernels: *const engine.Kernels, s: cuda.Stream, dir: []const u8) !*Drafter {
        const c = try cfg.readConfig(gpa, io, dir, &target.w.c);
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        defer ck.release();
        var loaded = try weights.Weights.load(target.d, &ck);
        errdefer loaded.deinit();
        var kernels = try ops.Kernels.load(target.d);
        errdefer kernels.unload();
        var scratch = try Scratch.init(target.d);
        errdefer scratch.deinit();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .target = target, .target_kernels = target_kernels, .s = s, .config = c, .loaded = loaded, .kernels = kernels, .scratch = scratch, .io = io };
        errdefer d.contexts.deinit(gpa);
        try d.reserve(1);
        errdefer for (&d.lanes) |*lane| if (lane.*) |*l| l.deinit();
        try d.warm();
        std.log.info("inkling2 CUDA DFlash2: loaded {s} (block={d}, top_k={d}, block_ms={d:.2})", .{ dir, c.block, c.top_k, d.step_ms * 7.0 });
        return d;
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
            d.lanes[i] = try Lane.init(d.target.d, d.s);
            d.reserved += 1;
        }
        if (streams >= 2 and d.n_shared == 0) try d.price(streams);
    }

    /// Shared rounds' prices once the target holds `streams` slots: its verify forwards and one held block.
    fn price(d: *Drafter, streams: u32) !void {
        const n = try round_costs.time(@constCast(d.target), d.target_kernels, d.s, d.io, streams, cfg.block_size, &d.shared);
        const near = try d.holdMs(1, 0);
        const full = try d.holdMs(1, cfg.window_size - 1); // the whole sliding window behind the block
        const two = try d.holdMs(2, cfg.window_size - 1);
        d.hold = .{.{ .streams = 1, .depth = cfg.block_size - 1, .ms = full }};
        d.n_shared = n;
        std.log.info("inkling2 CUDA DFlash2: a held block {d:.2} ms at position 0, {d:.2} at a full window; two {d:.2}", .{ near, full, two });
    }

    /// `k` serial held blocks at `anchor` as `holdFn` runs them (block, sync, download each), fastest of three.
    fn holdMs(d: *Drafter, k: usize, anchor: u64) !f64 {
        defer for (d.lanes[0..k]) |*l| l.*.?.reset();
        var best = std.math.inf(f64);
        for (0..4) |run| {
            const started = nowMs();
            for (d.lanes[0..k]) |*l| {
                try d.encodeBlock(&l.*.?, 2, anchor);
                try d.s.synchronize();
                var seq: [cfg.block_size]u32 = undefined;
                try d.scratch.seq.download(0, std.mem.sliceAsBytes(&seq));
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
        return .{ .fixed_block = true, .limit_shared_drafts = true, .depth = cfg.block_size - 1, .step_ms = d.step_ms, .prior = &draft_prior, .plain_guard = false, .shared_heads = timed, .stream_bytes = @intCast(streamBytes()), .shared_costs = d.shared[0..d.n_shared], .hold_costs = if (timed) &d.hold else &.{} };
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

    fn absorbRows(d: *Drafter, lane: *Lane, taps: u64, start: u64, rows: usize) !void {
        const s = &d.scratch;
        try d.linear(d.loaded.fc, taps, s.fcx.ptr, rows, cfg.hidden, 4 * cfg.hidden);
        try ops.norm16(&d.kernels, d.s, s.fcx.ptr, d.loaded.hidden_norm, s.hctx.ptr, rows, &d.config);
        for (d.loaded.layers, 0..) |layer, i| {
            try d.linear(layer.k_proj, s.hctx.ptr, s.ck.ptr, rows, cfg.kv_width, cfg.hidden);
            try d.linear(layer.v_proj, s.hctx.ptr, s.cv.ptr, rows, cfg.kv_width, cfg.hidden);
            try ops.ctxKv(&d.kernels, d.s, s.ck.ptr, s.cv.ptr, layer.k_norm, lane.k[i].ptr, lane.v[i].ptr, rows, start, &d.config);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        const row_bytes = cfg.taps_n * cfg.hidden * 2;
        const keep_window: u64 = cfg.window_size + cfg.block_size;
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
                try d.absorbRows(lane, f.buffer + offset, position, rows);
                position += rows;
            }
            lane.end = end;
            lane.held_len = 0;
        }
    }

    fn encodeBlock(d: *Drafter, lane: *Lane, pending: u32, anchor: u64) !void {
        if (anchor > std.math.maxInt(u32) - cfg.block_size or lane.from > anchor) return error.DraftContextGap;
        const s = &d.scratch;
        var ids: [cfg.block_size]u32 = @splat(d.config.mask);
        ids[0] = pending;
        try s.ids.uploadAsync(0, std.mem.sliceAsBytes(&ids), d.s.handle);
        try s.seq.uploadAsync(0, std.mem.asBytes(&pending), d.s.handle);
        try ops.embed(&d.kernels, d.s, s.ids.ptr, d.target.w.embed, d.target.w.embed_norm, s.resid.ptr, cfg.block_size, true, &d.config);
        const lo = @max(lane.from, (anchor + 1) -| cfg.window_size);
        const retained: u32 = @intCast(anchor - lo);
        const keys = retained + cfg.block_size;
        const a: ops.AttendArgs = .{
            .rows = cfg.block_size,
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
        for (d.loaded.layers, 0..) |layer, i| {
            try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, layer.in_norm, s.x.ptr, cfg.block_size, i > 0, &d.config);
            try d.linear(layer.attn_conv.proj, s.x.ptr, s.dyn.ptr, cfg.block_size, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, d.s, s.x.ptr, s.dyn.ptr, layer.attn_conv.base, s.xc.ptr, cfg.block_size, 0);
            try d.linear(layer.q_proj, s.xc.ptr, s.q_raw.ptr, cfg.block_size, cfg.query_width, cfg.hidden);
            try d.linear(layer.k_proj, s.xc.ptr, s.k_raw.ptr, cfg.block_size, cfg.kv_width, cfg.hidden);
            try d.linear(layer.v_proj, s.xc.ptr, s.v_raw.ptr, cfg.block_size, cfg.kv_width, cfg.hidden);
            try ops.blockQkv(&d.kernels, d.s, s.q_raw.ptr, s.k_raw.ptr, s.v_raw.ptr, layer.q_norm, layer.k_norm, s.q.ptr, s.kb.ptr, s.vb.ptr, anchor, &d.config);
            try ops.attend(&d.kernels, d.s, s.q.ptr, s.kb.ptr, s.vb.ptr, lane.k[i].ptr, lane.v[i].ptr, s.part.ptr, s.attn.ptr, a);
            try d.linear(layer.o_proj, s.attn.ptr, s.y.ptr, cfg.block_size, cfg.hidden, cfg.query_width);
            try ops.conv(&d.kernels, d.s, s.y.ptr, s.dyn.ptr, layer.attn_conv.base, s.yc.ptr, cfg.block_size, 1);
            try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, layer.post_norm, s.x.ptr, cfg.block_size, true, &d.config);
            try d.linear(layer.mlp_conv.proj, s.x.ptr, s.dyn.ptr, cfg.block_size, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, d.s, s.x.ptr, s.dyn.ptr, layer.mlp_conv.base, s.xc.ptr, cfg.block_size, 0);
            try d.linear(layer.gate_proj, s.xc.ptr, s.gate.ptr, cfg.block_size, cfg.intermediate, cfg.hidden);
            try d.linear(layer.up_proj, s.xc.ptr, s.up.ptr, cfg.block_size, cfg.intermediate, cfg.hidden);
            try ops.silu(&d.kernels, d.s, s.gate.ptr, s.up.ptr, s.act.ptr, cfg.block_size * cfg.intermediate);
            try d.linear(layer.down_proj, s.act.ptr, s.y.ptr, cfg.block_size, cfg.hidden, cfg.intermediate);
            try ops.conv(&d.kernels, d.s, s.y.ptr, s.dyn.ptr, layer.mlp_conv.base, s.yc.ptr, cfg.block_size, 1);
        }
        try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, d.loaded.norm, s.x.ptr, cfg.block_size, true, &d.config);
        const draft_rows = cfg.block_size - 1;
        const x_draft = s.x.ptr + cfg.hidden * 2;
        try d.linear(d.target.w.unembed, x_draft, s.logits.ptr, draft_rows, cfg.padded_vocab, cfg.hidden);
        try d.linear(d.loaded.hidden_proj, x_draft, s.hid.ptr, draft_rows, cfg.rank, cfg.hidden);
        try ops.topk(&d.kernels, d.s, s.logits.ptr, s.tval.ptr, s.tid.ptr, draft_rows);
        try ops.walk(&d.kernels, d.s, s.tval.ptr, s.tid.ptr, s.hid.ptr, d.loaded.pred_cb, d.loaded.succ_cb, s.seq.ptr, &d.config);
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        for (items) |item| {
            const lane = try d.laneFor(item.stream);
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            const anchor = item.position - 1;
            if (lane.end != anchor) return error.DraftContextGap;
            if (item.pending >= cfg.valid_vocab) return error.DraftToken;
            const depth: usize = @min(item.depth, cfg.block_size - 1);
            try d.encodeBlock(lane, item.pending, anchor);
            try d.s.synchronize();
            var seq: [cfg.block_size]u32 = undefined;
            try d.scratch.seq.download(0, std.mem.sliceAsBytes(&seq));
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
        d.step_ms = elapsed / 7.0;
    }
};

/// Entry point used by cuda_native.openDrafter after the real target model and stream exist.
pub fn open(gpa: std.mem.Allocator, io: std.Io, target: *const engine.Model, target_kernels: *const engine.Kernels, s: cuda.Stream, dir: []const u8) !Opened {
    const d = try Drafter.init(gpa, io, target, target_kernels, s, dir);
    return d.opened();
}

test "DFlash2 CUDA reserved lane initializes every retained K and V byte on its consuming stream" {
    const Probe = struct {
        const abi = cuda.abi;
        var next: u64 = 4096;
        var calls: usize = 0;
        var frees: usize = 0;
        var fail_at: usize = 0;
        var pending: bool = false;
        var pointers: [2 * cfg.layers_n]u64 = undefined;
        var sizes: [2 * cfg.layers_n]usize = undefined;
        var streams: [2 * cfg.layers_n]abi.Stream = undefined;
        var values: [2 * cfg.layers_n]u8 = undefined;
        fn alloc(ptr: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            ptr.* = next;
            next += n;
            return 0;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            std.debug.assert(!pending);
            frees += 1;
            return 0;
        }
        fn fill(ptr: abi.DevicePtr, value: u8, n: usize, stream: abi.Stream) callconv(.c) abi.Result {
            pointers[calls] = ptr;
            sizes[calls] = n;
            streams[calls] = stream;
            values[calls] = value;
            calls += 1;
            if (calls == fail_at) return abi.error_not_ready;
            pending = true;
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            pending = false;
            return 0;
        }
    };
    Probe.next = 4096;
    Probe.calls = 0;
    Probe.frees = 0;
    Probe.fail_at = 0;
    Probe.pending = false;
    var driver: cuda.Driver = undefined;
    driver.api.cuMemAlloc_v2 = Probe.alloc;
    driver.api.cuMemFree_v2 = Probe.free;
    driver.api.cuMemsetD8Async = Probe.fill;
    driver.api.cuStreamSynchronize = Probe.sync;
    var target: engine.Model = undefined;
    target.d = &driver;
    var d: Drafter = undefined;
    d.target = &target;
    d.s = .{ .d = &driver, .handle = @ptrFromInt(16) };
    d.reserved = 0;
    d.lanes = @splat(null);
    try d.reserve(1);
    defer d.lanes[0].?.deinit();
    try std.testing.expectEqual(@as(usize, 2 * cfg.layers_n), Probe.calls);
    for (d.lanes[0].?.k, d.lanes[0].?.v, 0..) |key, value, i| {
        for ([_]cuda.DeviceBuffer{ key, value }, 0..) |buffer, j| {
            const at = 2 * i + j;
            try std.testing.expectEqual(buffer.ptr, Probe.pointers[at]);
            try std.testing.expectEqual(buffer.len, Probe.sizes[at]);
            try std.testing.expectEqual(d.s.handle, Probe.streams[at]);
            try std.testing.expectEqual(@as(u8, 0), Probe.values[at]);
        }
    }
    Probe.calls = 0;
    Probe.fail_at = 2;
    try std.testing.expectError(error.NotReady, Lane.init(&driver, d.s));
    try std.testing.expectEqual(@as(usize, 2 * cfg.layers_n), Probe.frees);
    try std.testing.expect(!Probe.pending);
}

test "DFlash2 CUDA stream and scratch accounting cover every fixed ring" {
    try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
    try std.testing.expectEqual(@as(usize, 17), max_chunks);
    try std.testing.expectEqual(@as(u64, cfg.layers_n * 2 * 2176 * cfg.kv_width * 2), streamBytes());
    var expected: u64 = 0;
    for (scratchSizes()) |size| expected += size;
    try std.testing.expectEqual(expected, scratchBytes());
    try std.testing.expectEqual(@as(usize, cfg.window_size + cfg.block_size), cfg.ring_size - 120);
}

test "DFlash2 CUDA shared rounds are priced by the target's timed rows and a serial block a held stream" {
    const a = std.testing.allocator;
    var d: Drafter = undefined;
    d.step_ms = 0.25;
    d.n_shared = 0;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var wrapped = try lanes.drafted.Drafted.init(a, target.backend(), d.drafter());
    defer wrapped.deinit();
    const target_facts: lanes.Model = .{ .exact_width = 8 };
    const opened = wrapped.facts(target_facts); // at open: one stream reserved, nothing timed, shared rounds plain
    try std.testing.expect(!opened.shared_heads and opened.allocate_shared_drafts and opened.drafts == 7);
    for (&d.shared, round_costs.widths) |*c, w| c.* = .{ .width = w, .ms = 40 + @as(f64, @floatFromInt(w)) };
    d.n_shared = round_costs.widthsFor(4, cfg.block_size);
    d.hold = .{.{ .streams = 1, .depth = 7, .ms = 7.9 }};
    const m = wrapped.facts(target_facts); // the host's reserve wraps the target's own facts again
    try std.testing.expect(m.shared_heads and m.limit_shared_drafts and m.hold_costs.len == 1 and m.window_costs.len == 0);
    try std.testing.expectEqual(@as(f64, 4 * 7.9), lanes.hold_price.holdMs(m.hold_costs, 4, 3)); // serial: a block each
    var c = try lanes.Config.init(a, m, 8, 7);
    defer c.deinit(a);
    try std.testing.expectEqual(@as(?f64, 72), c.shared_costs.get(32)); // shared rounds priced
    try std.testing.expect(c.family_costs.empty()); // a lone round prices as before
}
