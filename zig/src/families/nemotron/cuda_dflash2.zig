//! --drafter's DFlash2 on Nemotron: the shared drafter and its launches over the target's taps, a ring a stream.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const st = @import("core").safetensors;
const df = @import("dflash");
const dense = @import("cuda_dense");
const Lanes = @import("cuda_lanes.zig").Cuda;
const taps = @import("cuda_taps.zig");
const config = @import("cuda_dflash2_config.zig");
const seconds = @import("cuda_engine.zig").seconds;

const Ops = dense.dflash2_ops.Ops;
const Inner = df.drafter.Drafter(lanes);
const Buffer = cuda.DeviceBuffer;
const Context = df.operators.Context;

/// The blocks a timed pass stacks: a stream's alone, up to the most one pass takes.
const stacks = [_]u32{ 1, 2, 4, df.execution.max_streams };

/// Acceptance by depth, until a stream has its own.
pub const prior = [_]f64{ 0.63, 0.62, 0.68, 0.75, 0.73, 0.77, 0.74 };

pub const Draft = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    target: *Lanes,
    file: st.File,
    graph: df.weights.Graph,
    silu: cuda.Module,
    ops: *Ops,
    rows: Buffer, // tapped rows out of a stream's ring, in order: the drafter reads one run of them
    inner: Inner,
    absorb_ms: f64, // one row's absorb pass, timed at load
    holds: [2 * stacks.len]lanes.hold_price.HoldCost, // so many streams' blocks: a pass timed at load, past eight two
    timed: usize, // of those: a block's alone until `reserve` times the stacked ones
    table: lanes.drafter.Drafter.VTable, // the shared drafter's, its facts with this family's guard and bytes

    /// The draft at `dir` as `bits` prepares it, its config refused before any tensor; the engine's taps armed last.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, target: *Lanes, dir: []const u8, bits: u8) !*Draft {
        const form = try dense.dflash2.prepared(bits);
        const e = target.e;
        if (e.w.mtp != null) return error.DFlash2BesideHead;
        const c = try config.read(gpa, io, dir, .{ .hidden = e.c.hidden, .vocab = e.c.vocab, .layers = e.c.layers });
        const m = if (e.k.modelopt) |*x| x else return error.DFlash2TargetFormat;
        if (!e.w.embed.bf16 or target.lanes.count() != 0) return error.DFlash2TargetFormat;
        const head: cuda.qmmf.Weight = switch (e.w.head) {
            .bf16, .fp8, .fp8g, .mxfp8, .nvfp4 => |w| w,
            else => return error.DFlash2TargetFormat,
        };
        const x = try gpa.create(Draft);
        errdefer gpa.destroy(x);
        const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(path);
        x.file = st.File.open(gpa, io, path) catch return error.DFlash2Weights;
        errdefer x.file.close(io);
        x.graph = try df.weights.loadOwn(gpa, .{ .source = .{ .ptr = &x.file, .getFn = tensor }, .names = x.file.names.keys() }, c);
        errdefer x.graph.deinit();
        x.silu = try cuda.Module.load(e.ctx.d, cuda.kernels.lfm2);
        errdefer x.silu.unload();
        const kernels: dense.dflash2_ops.Kernels = .{ .lane = &m.lane, .norms = &e.k.norms, .embed = &e.k.emb, .silu_mul = try x.silu.function("tf_lfm2_silu_mul") };
        const streams = dense.backend.round_rows; // slots alone: a stream's caches are made as it opens
        const stack = stackOf(form.mode);
        x.ops = try Ops.init(gpa, .{ .d = e.ctx.d, .s = e.stream, .k = kernels, .embed = e.w.embed.w, .head = head, .hidden = e.c.hidden, .vocab = e.c.vocab, .round_head = true, .stack = stack }, &x.graph, streams, form.mode);
        errdefer x.ops.deinit();
        x.rows = try Buffer.alloc(e.ctx.d, df.drafter.chunk * @as(usize, c.tapWidth()) * 2);
        errdefer {
            cuda.completion.drain(e.ctx.d, e.stream, "the DFlash2 drafter's rows did not drain before a failed load freed them");
            x.rows.free();
        }
        try x.rows.fill8(0, e.stream.handle);
        x.gpa = gpa;
        x.io = io;
        x.target = target;
        x.inner = try Inner.init(gpa, x.ops.ops(), &x.graph, .{ .ptr = x, .taps = tapped, .cache = cache, .taps_stacked = tappedStacked }, c.depth(), 0, streams);
        errdefer x.inner.deinit();
        x.inner.preparation = form;
        x.absorb_ms = try x.absorbMs(1);
        const block = try x.blockMs(1);
        x.inner.step_ms = block / @as(f64, @floatFromInt(c.depth()));
        x.holds[0] = .{ .streams = 1, .depth = c.depth(), .ms = block };
        x.timed = 1;
        x.inner.stack, x.inner.absorb_streams, x.inner.batched = .{ stack, stack, stack > 1 };
        const width = if (form.mode == .bf16_reference) "BF16" else if (x.ops.head_copy == null) "NVFP4" else "NVFP4 on a copy of the head";
        std.log.info("nemotron: DFlash2 drafts {d} a block in {s}, {d:.2} ms a pass, {d:.2} ms an absorb", .{ c.depth(), width, block, x.absorb_ms });
        x.wire();
        try taps.arm(e, x.graph.config.tapIds(), ringRows(c));
        x.inner.stream_bytes = Ops.slotBytes(c) + e.tapBytes();
        return x;
    }

    pub fn deinit(x: *Draft) void {
        cuda.completion.drain(x.target.e.ctx.d, x.target.e.stream, "the DFlash2 drafter's rows did not drain before they were freed");
        x.inner.deinit();
        x.rows.free();
        x.ops.deinit();
        x.silu.unload();
        x.graph.deinit();
        x.file.close(x.io);
        x.gpa.destroy(x);
    }

    /// The shared drafter's calls with this family's facts: `inner` is made before it.
    pub fn wire(x: *Draft) void {
        x.table = x.inner.drafter().vtable.*;
        x.table.facts = facts;
    }

    pub fn drafter(x: *Draft) lanes.drafter.Drafter {
        return .{ .kind = "DFlash2", .lazy = true, .ptr = &x.inner, .vtable = &x.table };
    }

    /// The draft caches of the first `streams` slots, made now rather than at a request; their stacked blocks timed.
    pub fn reserve(x: *Draft, streams: u32) !void {
        if (streams > x.inner.entries.len) return error.DFlash2TooManyStreams;
        for (0..streams) |i| _ = try x.ops.reset(i);
        while (x.timed < stacks.len and stacks[x.timed] <= @min(streams, x.inner.stack)) : (x.timed += 1) {
            const n = stacks[x.timed];
            const absorb = try x.absorbMs(n);
            const ms = try x.blockMs(n);
            x.holds[x.timed] = .{ .streams = n, .depth = x.inner.depth, .ms = stackCost(ms, absorb, x.absorb_ms) };
            std.log.info("nemotron: DFlash2 drafts {d} streams' blocks in {d:.2} ms a pass, {d:.2} ms an absorb", .{ n, ms, absorb });
        }
        if (x.timed == stacks.len) x.timed += secondPasses(&x.holds, streams, x.absorb_ms);
    }

    /// The shared drafter's facts: a plain round competes with a drafted one, and owes its rows until the next draft.
    pub fn facts(p: *anyopaque) lanes.drafter.Facts {
        const inner: *Inner = @ptrCast(@alignCast(p));
        const x: *Draft = @fieldParentPtr("inner", inner);
        var f = inner.drafter().facts();
        f.plain_guard = true;
        f.lazy_rows = @min(lanes.drafter.owed_max, inner.graph.config.span()); // the ring keeps them past a verify
        f.absorb_ms = x.absorb_ms;
        f.prior = &prior;
        f.copy_first = true; // a stream with a copy ahead needs no block pass
        f.copy_match = 12; // beside these drafts a copy needs a longer match, as in qwen3_5 and Inkling
        f.zero_streams = true;
        f.limit_shared_drafts = true;
        f.hold_costs = x.holds[0..x.timed];
        f.lone_chances = true; // the block's own; a shared round prices its blocks by the rates
        return f;
    }

    /// An absorb pass of a row from each of `n` slots: the fastest of eight, in ms.
    fn absorbMs(x: *Draft, n: u32) !f64 {
        const span = x.graph.config.span();
        var rows: [df.execution.max_streams]df.execution.Span = undefined;
        var next: [rows.len]Context = undefined;
        for (rows[0..n], next[0..n], 0..) |*r, *c, i| {
            r.* = .{ .stream = @intCast(i), .first = @intCast(i), .rows = 1 };
            c.* = kept(try x.ops.reset(i), 0, span);
        }
        var best = std.math.inf(f64);
        for (0..8) |i| {
            const before = next;
            for (next[0..n]) |*c| c.* = kept(c.cache, i + 1, span);
            const positions: [rows.len]u64 = @splat(i);
            const t0 = std.Io.Clock.awake.now(x.io);
            try df.execution.appendStacked(x.inner.ops, &x.graph, x.inner.preparation, before[0..n], .{ .taps = try x.ops.tapView(x.rows.ptr, n), .positions = positions[0..n], .spans = rows[0..n] }, next[0..n]);
            try x.target.e.stream.synchronize();
            best = @min(best, seconds(x.io, t0) * 1e3);
        }
        return best;
    }

    /// The context a cache holds after `end` rows: a window's, less the row a block starts from.
    pub fn kept(handle: u64, end: u64, span: u64) Context {
        return .{ .cache = handle, .begin = end -| (span - 1), .end = end };
    }

    /// A pass of `n` slots' blocks, a context row each: the fastest of eight, in ms (the driver stalls the first).
    fn blockMs(x: *Draft, n: u32) !f64 {
        const ops = x.inner.ops;
        const c = x.graph.config;
        const absorbed: [df.execution.max_streams]?df.execution.Absorb = @splat(null); // before the clock starts
        var streams: [absorbed.len]df.execution.Stream = undefined;
        for (streams[0..n], 0..) |*s, i| {
            const handle = try x.ops.reset(i);
            s.* = .{ .context = .{ .cache = handle, .begin = 0, .end = 1 }, .anchor = 0 };
            try df.execution.append(ops, &x.graph, x.inner.preparation, .{ .cache = handle, .begin = 0, .end = 0 }, try x.ops.tapView(x.rows.ptr, 1), &.{0}, s.context);
        }
        var best = std.math.inf(f64);
        for (0..8) |_| {
            const t0 = std.Io.Clock.awake.now(x.io);
            if (n == 1) {
                var l = try df.execution.forwardBlock(ops, &x.graph, x.inner.preparation, streams[0].context, 0, c.block);
                l.deinit();
            } else {
                const frame = try ops.vtable.begin(ops.ptr);
                defer ops.vtable.release(ops.ptr, frame);
                var ls: [absorbed.len]df.operators.Lattice = undefined;
                try df.execution.absorbBlocks(ops, &x.graph, x.inner.preparation, frame, absorbed[0..n], null, streams[0..n], c.block, ls[0..n]);
                for (ls[0..n]) |*l| l.deinit();
            }
            best = @min(best, seconds(x.io, t0) * 1e3);
        }
        return best;
    }

    fn tensor(p: *anyopaque, name: []const u8) anyerror!@import("core").dflash_checkpoint.Tensor {
        const f: *const st.File = @ptrCast(@alignCast(p));
        return f.get(name) orelse error.MissingTensor;
    }

    fn of(p: *anyopaque) *Draft {
        return @ptrCast(@alignCast(p));
    }

    fn tapped(p: *anyopaque, s: *lanes.Stream, start: u64, count: u32) anyerror!df.operators.View {
        return tappedStacked(p, &.{s}, &.{start}, &.{count});
    }

    /// Each stream's tapped rows [start, start + count) out of its ring, which wraps, as one run after another.
    fn tappedStacked(p: *anyopaque, streams: []const *lanes.Stream, starts: []const u64, counts: []const u32) anyerror!df.operators.View {
        const x = of(p);
        const e = x.target.e;
        const row = @as(usize, x.graph.config.tapWidth()) * 2;
        var rows: u32 = 0;
        for (streams, starts, counts) |s, start, count| {
            const l = x.target.lanes.getPtr(s) orelse return error.UnknownStream;
            const ring = l.seq.taps orelse return error.TapsNotArmed;
            if (count == 0 or count > df.drafter.chunk - rows) return error.DFlash2AbsorbRows;
            for (spans(start, count, e.tap_rows)) |r| if (r.n > 0) {
                try e.ctx.d.check(e.ctx.d.api.cuMemcpyDtoDAsync_v2(x.rows.ptr + (rows + r.to) * row, ring.ptr + r.from * row, r.n * row, e.stream.handle), "cuMemcpyDtoDAsync");
            };
            rows += count;
        }
        return x.ops.tapView(x.rows.ptr, rows);
    }

    /// The stream's draft caches: the drafter's entry for it (or the first free one) names them.
    fn cache(p: *anyopaque, s: *lanes.Stream) anyerror!u64 {
        const x = of(p);
        for (x.inner.entries, 0..) |en, i| if (en.stream == s) return x.ops.reset(i);
        for (x.inner.entries, 0..) |en, i| if (en.stream == null) return x.ops.reset(i);
        return error.DFlash2TooManyStreams;
    }
};

/// Streams one pass takes. A BF16 drafter's blocks run one by one: a cheaper pass would draft more of what it misses.
pub fn stackOf(mode: df.operators.Mode) u32 {
    return if (mode == .bf16_reference) 1 else df.execution.max_streams;
}

/// What several streams' drafts cost past the lone absorb a round is charged: their stacked blocks and rows.
pub fn stackCost(block_ms: f64, stacked_ms: f64, absorb_ms: f64) f64 {
    return block_ms + stacked_ms - absorb_ms;
}

/// Prices the streams past a full stack, whose blocks take a second pass, after the timed ones; how many it added.
pub fn secondPasses(holds: *[2 * stacks.len]lanes.hold_price.HoldCost, streams: u32, absorb_ms: f64) usize {
    const full = holds[stacks.len - 1];
    for (holds[0..stacks.len], holds[stacks.len..], 0..) |one, *two, i| {
        if (full.streams + one.streams > streams) return i;
        two.* = .{ .streams = full.streams + one.streams, .depth = full.depth, .ms = full.ms + one.ms + absorb_ms };
    }
    return stacks.len;
}

/// Rows a stream's ring holds: the drafter's window and a verify's rows past it.
pub fn ringRows(c: config.Config) usize {
    return @as(usize, c.span()) + @import("cuda_state.zig").max_rows;
}

/// Rows [start, start + count) of a ring of `cap`, as the runs before and after it wraps.
pub fn spans(start: u64, count: usize, cap: usize) [2]struct { from: usize, to: usize, n: usize } {
    const at: usize = @intCast(start % cap);
    const first = @min(count, cap - at);
    return .{ .{ .from = at, .to = 0, .n = first }, .{ .from = 0, .to = first, .n = count - first } };
}

/// The refusals a DFlash2 --drafter words; null: not one of these.
pub fn words(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.DFlash2BesideHead => "--drafter: this checkpoint drafts with its own MTP head, and DFlash2 on Nemotron serves targets without one: serve it without --drafter",
        error.DFlash2TargetFormat => "--drafter: DFlash2 on Nemotron reads a ModelOpt checkpoint's bf16 embeddings and its own head; this checkpoint's are in another format",
        error.BadDraftConfig => null, // LiLiCorr's
        error.DFlash2MtpFlags => "--mtp-drafts and --mtp-confidence tune the MTP head, and with --drafter DFlash2 drafts instead: serve without them",
        error.DFlash2Config => "--drafter: the drafter's config.json is not a DFlash2 config this server serves (the log names the field)",
        error.DrafterBitsUnsupported => "--drafter-bits: a DFlash2 drafter on Nemotron takes 4 (NVFP4, rounded at load) or 0 (bf16, as published), a LiLiCorr one 4",
        error.TapsNeedOneSegment => "--drafter: a drafter's taps need whole prompt chunks: serve it without --segments or TF_CUDA_SEGMENTS",
        else => dense.dflash2.words(err),
    };
}

test {
    _ = @import("cuda_dflash2_test.zig");
}
