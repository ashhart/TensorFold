//! Sampled draws on gathered GLM logits. Each rank uses the sequence's keyed CUDA rule.

const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const Span = @import("cuda_shard.zig").Span;
const Exchange = @import("cuda_forward.zig").Exchange;
pub const Processor = @import("cuda_repetition_device.zig").Processor;

pub const Sampling = lanes.Sampling;

/// The request's rule as the engine runs it: null (or temperature 0) decodes greedily.
pub fn check(s: ?Sampling) ?Sampling {
    const x = s orelse return null;
    return if (x.temperature > 0) x else null;
}

pub const Rule = cuda.sample.Rule;
const window_rows = @import("cuda_state.zig").window_rows;

/// Each verification row draws under its own sequence's seed and position.
pub const RowRules = struct {
    rules: [window_rows]Rule = undefined,
    meta: [window_rows]i32 = undefined,
    len: usize = 0,

    pub fn append(plan: *RowRules, rows: usize, first: u64, r: Rule) void {
        std.debug.assert(first >= 1 and plan.len + rows <= window_rows);
        for (0..rows) |i| {
            plan.rules[plan.len] = r;
            plan.meta[plan.len] = @intCast(first - 1 + i);
            plan.len += 1;
        }
    }
};

/// The rule sample.cu reads for `s` (cuda.sample.rule over lanes.gpu_rule).
pub fn rule(s: Sampling) Rule {
    return cuda.sample.rule(s);
}

/// A rank's logits rows: bf16 [rows][its vocabulary span].
pub const Local = struct { rank: usize, logits: u64 };

/// The gather's BF16 rank blocks occupy the same extent as the whole vocabulary rows.
pub fn stagingBytes(vocab: usize, rows: usize) usize {
    return rows * vocab * @sizeOf(u16);
}

/// Gather the packed forward's vocabulary shards and draw all sampled rows on each rank.
pub fn drawShared(e: *@import("cuda_engine.zig").Engine, logits: u64, plan: *const RowRules, out: []u32) !void {
    try e.smp.gather(e.stream, e.exchange(), e.spans, &.{.{ .rank = e.share.rank, .logits = logits }}, plan.len, e.smp.stage.ptr, e.smp.full.ptr);
    try e.smp.drawRows(e.stream, plan, out);
    try e.checkGathers();
}

pub const Sampler = struct {
    d: *const cuda.Driver,
    module: cuda.Module,
    draws: cuda.sample.Draws,
    tf_logprob_rows: cuda.Function,
    tf_grammar_mask: cuda.Function,
    vocab: usize,
    rows: usize,
    full: cuda.DeviceBuffer, // bf16 [rows][vocab]: every rank's columns in place
    stage: cuda.DeviceBuffer, // bf16, rows * vocab: every rank's columns as one block a rank (gather)
    rule: cuda.DeviceBuffer,
    meta: cuda.DeviceBuffer,
    tok: cuda.DeviceBuffer,
    waiter: cuda.host_wait.Waiter = .{}, // TF_CUDA_HOST_WFE: the draw's parked wait
    repetition_draw: ?cuda.Function = null,
    repetition_greedy: ?cuda.Function = null,

    pub fn init(d: *const cuda.Driver, vocab: usize, rows: usize) !Sampler {
        var m = try cuda.Module.load(d, cuda.kernels.sample);
        errdefer m.unload();
        const draws = try cuda.sample.Draws.resolve(m);
        const lp = try m.function("tf_logprob_rows");
        const gm = try m.function("tf_grammar_mask");
        var full = try cuda.DeviceBuffer.alloc(d, rows * vocab * 2);
        errdefer full.free();
        var stage = try cuda.DeviceBuffer.alloc(d, stagingBytes(vocab, rows));
        errdefer stage.free();
        var r = try cuda.DeviceBuffer.alloc(d, rows * @sizeOf(Rule));
        errdefer r.free();
        var meta = try cuda.DeviceBuffer.alloc(d, @max(rows, 4) * @sizeOf(i32));
        errdefer meta.free();
        var tok = try cuda.DeviceBuffer.alloc(d, rows * 4);
        errdefer tok.free();
        return .{ .d = d, .module = m, .draws = draws, .tf_logprob_rows = lp, .tf_grammar_mask = gm, .vocab = vocab, .rows = rows, .full = full, .stage = stage, .rule = r, .meta = meta, .tok = tok };
    }

    pub fn deinit(s: *Sampler) void {
        s.waiter.deinit();
        s.tok.free();
        s.meta.free();
        s.rule.free();
        s.stage.free();
        s.full.free();
        s.module.unload();
    }

    pub fn appendDrawArgs(s: *const Sampler, args: *cuda.Args) void {
        args.add(s.full.ptr);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(s.rule.ptr);
        args.add(s.meta.ptr);
        args.add(@as(i32, 0));
        args.add(s.tok.ptr);
        args.add(@as(u64, 0));
    }

    /// Loads the active entry points once; the identity path keeps the original allocation untouched.
    pub fn prepareProcessor(s: *Sampler, rows: usize) !void {
        if (rows > s.rows or rows > @import("cuda_repetition.zig").max_rows) return error.WindowTooWide;
        if (s.repetition_draw != null) return;
        s.repetition_draw = try s.module.function("tf_draw_repetition");
        s.repetition_greedy = try s.module.function("tf_greedy_repetition");
    }

    /// The transform stays F32 inside the selected kernel; the whole BF16 input rows remain unchanged.
    pub fn drawProcessed(s: *Sampler, stream: cuda.Stream, rows: usize, first: u64, r: ?Rule, p: Processor, out: []u32) !void {
        if (rows == 0 or rows > s.rows or out.len < rows or first == 0) return error.WindowTooWide;
        var args: cuda.Args = .{};
        args.add(s.full.ptr);
        args.add(@as(u32, @intCast(s.vocab)));
        if (r) |rule_value| {
            try s.rule.uploadAsync(0, std.mem.asBytes(&rule_value), stream.handle);
            const meta = [4]i32{ @intCast(first - 1), 0, 0, 0 };
            try s.meta.uploadAsync(0, std.mem.asBytes(&meta), stream.handle);
            args.add(s.rule.ptr);
            args.add(s.meta.ptr);
            args.add(@as(i32, 0));
            args.add(s.tok.ptr);
            args.add(@as(u64, 0));
        }
        args.add(p.bits);
        args.add(p.words);
        args.add(p.factors);
        if (r == null) args.add(s.tok.ptr);
        const kernel = if (r == null) s.repetition_greedy.? else s.repetition_draw.?;
        try cuda.launch.launch(kernel, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try s.waiter.synchronize(stream);
        try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
    }

    /// `rows` rows of `mine` -> `out`, tokens at positions first, first + 1, ...; `spans`: every rank's, rank order.
    pub fn draw(s: *Sampler, stream: cuda.Stream, exchange: Exchange, spans: []const Span, mine: []const Local, rows: usize, first: u64, r: Rule, out: []u32) !void {
        try s.gather(stream, exchange, spans, mine, rows, s.stage.ptr, s.full.ptr);
        // Structured draws use drawFull after applying their per-row masks.
        if (r.top_k == 0) return s.drawFull(stream, rows, first, r, out);
        var plan: RowRules = .{};
        plan.append(rows, first, r);
        try s.drawRows(stream, &plan, out);
    }

    /// `rows` whole rows already in `full` -> `out` under `r`, tokens at positions first, first + 1, ...
    pub fn drawFull(s: *Sampler, stream: cuda.Stream, rows: usize, first: u64, r: Rule, out: []u32) !void {
        std.debug.assert(rows <= s.rows and out.len >= rows and first >= 1);
        try s.rule.uploadAsync(0, std.mem.asBytes(&r), stream.handle);
        const meta = [4]i32{ @intCast(first - 1), 0, 0, 0 }; // row r keys meta[0] + r + 1
        try s.meta.uploadAsync(0, std.mem.asBytes(&meta), stream.handle);
        var args: cuda.Args = .{};
        s.appendDrawArgs(&args);
        try cuda.launch.launch(s.draws.draw_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try s.waiter.synchronize(stream);
        try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
    }

    pub fn drawRows(s: *Sampler, stream: cuda.Stream, plan: *const RowRules, out: []u32) !void {
        const rows = plan.len;
        std.debug.assert(rows <= s.rows and out.len >= rows);
        try s.rule.uploadAsync(0, std.mem.sliceAsBytes(plan.rules[0..rows]), stream.handle);
        try s.meta.uploadAsync(0, std.mem.sliceAsBytes(plan.meta[0..rows]), stream.handle);
        // The rank-block staging rows are free once gather's strided copies run on this stream.
        const scratch = if (s.stage.len >= rows * cuda.sample.Draws.row_scratch) s.stage.ptr else null;
        try s.draws.drawRows(stream, s.full.ptr, s.vocab, s.rule.ptr, s.meta.ptr, s.tok.ptr, rows, scratch);
        try s.waiter.synchronize(stream);
        try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
    }

    /// `full` (bf16 [rows][vocab]) whole on every rank: one broadcast a rank into `stage`, one strided copy a rank.
    pub fn gather(s: *const Sampler, stream: cuda.Stream, exchange: Exchange, spans: []const Span, mine: []const Local, rows: usize, stage: u64, full: u64) !void {
        switch (exchange) {
            .local => for (mine) |l| try s.place(stream, full, l.logits, spans[l.rank], rows),
            .nccl => |x| {
                try x.lib.group(Spread{ .lib = x.lib, .comm = x.comm, .stream = stream, .stage = stage, .spans = spans, .mine = mine, .rows = rows }, Spread.post);
                for (spans) |span| try s.place(stream, full, stage + rows * span.lo * 2, span, rows);
            },
        }
    }

    /// One rank's columns (bf16 [rows][span], packed) into their columns of `full`.
    fn place(s: *const Sampler, stream: cuda.Stream, full: u64, src: u64, span: Span, rows: usize) !void {
        const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = span.len() * 2, .dst = full + span.lo * 2, .dst_pitch = s.vocab * 2, .width = span.len() * 2, .height = rows };
        try s.d.check(s.d.api.cuMemcpy2DAsync_v2(&p, stream.handle), "cuMemcpy2DAsync");
    }

    /// `indices.len` selected rows of `logits` made whole in `full` (bf16 [indices.len][vocab]) on every rank.
    pub fn gatherIndexed(s: *const Sampler, stream: cuda.Stream, exchange: Exchange, spans: []const Span, rank: usize, logits: u64, indices: []const usize, full: u64) !void {
        const n = indices.len;
        if (n > s.rows or rank >= spans.len) return error.IndexedGatherExtent;
        if (n == 0) return;
        const span = spans[rank];
        const staged = s.stage.ptr + n * span.lo * 2;
        for (indices, 0..) |src, row| try s.copy(stream, staged + row * span.len() * 2, logits + src * span.len() * 2, span.len() * 2);
        switch (exchange) {
            .local => try s.place(stream, full, staged, span, n),
            .nccl => |x| {
                try x.lib.group(Spread{ .lib = x.lib, .comm = x.comm, .stream = stream, .stage = s.stage.ptr, .spans = spans, .mine = &.{}, .rows = n }, Spread.post);
                for (spans) |part| try s.place(stream, full, s.stage.ptr + n * part.lo * 2, part, n);
            },
        }
    }

    /// Launch rows under each stream's own rule and position; the shared caller owns the completion barrier.
    pub fn launchMany(s: *Sampler, stream: cuda.Stream, rules: []const Rule, firsts: []const u64) !void {
        std.debug.assert(rules.len == firsts.len and rules.len <= s.rows and rules.len <= window_rows);
        const n = rules.len;
        if (n == 0) return;
        var metas: [window_rows]i32 = undefined;
        for (firsts, metas[0..n]) |first, *meta| {
            std.debug.assert(first >= 1);
            meta.* = @intCast(first - 1);
        }
        try s.rule.uploadAsync(0, std.mem.sliceAsBytes(rules), stream.handle);
        try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..n]), stream.handle);
        const scratch = if (s.stage.len >= n * cuda.sample.Draws.row_scratch) s.stage.ptr else null;
        try s.draws.drawRows(stream, s.full.ptr, s.vocab, s.rule.ptr, s.meta.ptr, s.tok.ptr, n, scratch);
    }

    /// Structured output: each of `rows` whole rows in `full` keeps its allowed tokens (`words` u32 a row at `bits`).
    pub fn mask(s: *const Sampler, stream: cuda.Stream, rows: usize, bits: u64, words: usize) !void {
        var args: cuda.Args = .{};
        args.add(s.full.ptr);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(bits);
        args.add(@as(u32, @intCast(words)));
        try cuda.launch.launch(s.tf_grammar_mask, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
    }

    /// sample.cu's logprob words of `rows` whole rows at `full`: each row's pick in `picks`, its `k` best, its rank.
    pub fn logprobRows(s: *const Sampler, stream: cuda.Stream, full: u64, rows: usize, picks: u64, k: u8, out: u64) !void {
        var args: cuda.Args = .{};
        args.add(full);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(picks);
        args.add(@as(u32, k));
        args.add(@as(u32, 1)); // the rank too: vLLM's prompt_logprobs give it
        args.add(out);
        try cuda.launch.launch(s.tf_logprob_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
    }

    /// The whole rows a draw read (bf16 [rows][vocab]), for checks against the host rule.
    pub fn rowsRead(s: *const Sampler, rows: usize, host: []u16) !void {
        try s.full.download(0, std.mem.sliceAsBytes(host[0 .. rows * s.vocab]));
    }

    fn copy(s: *const Sampler, stream: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
        try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.handle), "cuMemcpyDtoDAsync");
    }
};

test "rules as nemotron/cuda_sampler fills them; temperature 0 is greedy" {
    const s: Sampling = .{ .seed = 1234, .temperature = 0.5, .top_k = 20, .top_p = 0.95 };
    const r = rule(check(s).?);
    try std.testing.expectEqual(@as(f32, 2.0), r.inv_t);
    try std.testing.expectEqual(@as(u32, 20), r.top_k);
    try std.testing.expect(std.math.isInf(r.min_log));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Rule));
    try std.testing.expectEqual(@as(?Sampling, null), check(.{ .seed = 0, .temperature = 0 }));
}

test "GLM sampler rule: the hand-built rule it replaced, byte for byte; check is ruleFor's gate" {
    const Hand = extern struct { seed: u64, inv_t: f32, top_p: f32, near: f32, min_log: f32, top_k: u32, pad: u32 = 0 };
    const inf = std.math.inf(f64);
    const seeds = [_]u64{ 0, 1234, 1 << 63 | 5, std.math.maxInt(u64) };
    const temps = [_]f64{ -1, 0, 1e-9, 1e-6, 0.5, 0.7, 1, 2, inf };
    const ks = [_]u32{ 0, 1, 20, 1024, 1025 };
    const ps = [_]f64{ 0, 0.5, 0.95, 1, 1.5 };
    const mins = [_]f64{ -1, 0, 1e-12, 0.05, 1 };
    var sampled: usize = 0;
    for (seeds) |seed| for (temps) |t| for (ks) |k| for (ps) |p| for (mins) |m| {
        const s: Sampling = .{ .seed = seed, .temperature = t, .top_k = k, .top_p = p, .min_p = m };
        const h: Hand = .{ .seed = s.seed, .inv_t = @floatCast(1.0 / @max(s.temperature, 1e-6)), .top_p = @floatCast(s.top_p), .near = 20.0, .min_log = @floatCast(s.minLog()), .top_k = s.top_k };
        const r = rule(s);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&h), std.mem.asBytes(&r));
        const via = cuda.sample.ruleFor(@as(?Sampling, s));
        try std.testing.expectEqual(check(s) == null, via == null);
        if (via) |v| {
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&h), std.mem.asBytes(&v));
            sampled += 1;
        }
    };
    try std.testing.expectEqual(@as(usize, 4 * 7 * 5 * 5 * 5), sampled);
    try std.testing.expect(cuda.sample.ruleFor(@as(?Sampling, null)) == null);
}

/// Each rank's columns as one block from that rank (spans may differ in width: TP=3), in one group: world broadcasts.
const Spread = struct {
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    stream: cuda.Stream,
    stage: u64,
    spans: []const Span,
    mine: []const Local,
    rows: usize,

    fn post(t: Spread) anyerror!void {
        for (t.spans, 0..) |span, q| {
            const at = t.stage + t.rows * span.lo * 2;
            var send = at;
            for (t.mine) |l| if (l.rank == q) {
                send = l.logits;
            };
            try t.lib.check(t.lib.api.ncclBroadcast(send, at, t.rows * span.len(), .bf16, @intCast(q), t.comm, t.stream.handle), "ncclBroadcast");
        }
    }
};

test "GLM sampler PROB output is absent from storage and launch" {
    try std.testing.expect(!@hasField(Sampler, "prob"));
    try std.testing.expect(comptime @hasDecl(Sampler, "appendDrawArgs"));
    if (comptime @hasDecl(Sampler, "appendDrawArgs")) {
        var sampler: Sampler = undefined;
        sampler.full = .{ .d = undefined, .ptr = 0x1000, .len = 0 };
        sampler.vocab = 17;
        sampler.rule = .{ .d = undefined, .ptr = 0x2000, .len = 0 };
        sampler.meta = .{ .d = undefined, .ptr = 0x3000, .len = 0 };
        sampler.tok = .{ .d = undefined, .ptr = 0x4000, .len = 0 };
        var args: cuda.Args = .{};
        sampler.appendDrawArgs(&args);
        const expected = [_]u64{ 0x1000, 17, 0x2000, 0x3000, 0, 0x4000, 0 };
        try std.testing.expectEqual(expected.len, args.count);
        try std.testing.expectEqual(@as(u16, 8), args.sizes[6]);
        for (expected, 0..) |value, i| try std.testing.expectEqual(@as(?u64, value), args.integer(i));
    }
}

fn stubApiFn(comptime FnPtr: type) FnPtr {
    const info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const P = info.param_types;
    return switch (P.len) {
        0 => &struct {
            fn f() callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_found;
            }
        }.f,
        1 => &struct {
            fn f(_: P[0].?) callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_found;
            }
        }.f,
        2 => &struct {
            fn f(_: P[0].?, _: P[1].?) callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_found;
            }
        }.f,
        3 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?) callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_found;
            }
        }.f,
        4 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?) callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_found;
            }
        }.f,
        5 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?) callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_found;
            }
        }.f,
        11 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?, _: P[5].?, _: P[6].?, _: P[7].?, _: P[8].?, _: P[9].?, _: P[10].?) callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_found;
            }
        }.f,
        else => @compileError("unsupported cuda.abi.Api arity"),
    };
}

test "GLM DFlash2, MTP, and sampler draws route through host_wait.Waiter with exact sync counts" {
    const Fake = struct {
        var syncs: usize = 0;
        var copies: usize = 0;
        fn ctxGetDevice(dev: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            dev.* = 0;
            return cuda.abi.success;
        }
        fn devAttr(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return cuda.abi.success;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return cuda.abi.success;
        }
        fn dtoh(dst: ?*anyopaque, _: u64, n: usize) callconv(.c) cuda.abi.Result {
            copies += 1;
            if (dst) |p| @memset(@as([*]u8, @ptrCast(p))[0..n], 0x5a);
            return cuda.abi.success;
        }
    };
    const StubGroup = struct {
        pub fn check(_: *const @This()) !void {}
    };
    const FakeEngine = struct {
        d: *const cuda.Driver,
        stream: cuda.Stream,
        waiter: cuda.host_wait.Waiter = .{},
        group: ?*const StubGroup = null,
    };
    Fake.syncs = 0;
    Fake.copies = 0;
    var api: cuda.abi.Api = undefined;
    const info = @typeInfo(cuda.abi.Api).@"struct";
    inline for (info.field_names, info.field_types) |name, T| @field(api, name) = stubApiFn(T);
    api.cuCtxGetDevice = Fake.ctxGetDevice;
    api.cuDeviceGetAttribute = Fake.devAttr;
    api.cuStreamSynchronize = Fake.sync;
    api.cuMemcpyDtoH_v2 = Fake.dtoh;
    var drv: cuda.Driver = .{ .lib = undefined, .api = api, .func_name = null, .write_value32 = null };
    defer cuda.download_stage.closeDriver(&drv);
    var e: FakeEngine = .{ .d = &drv, .stream = .{ .d = &drv, .handle = null } };
    defer e.waiter.deinit();
    const block = @import("dflash_block.zig");
    const Drafter = @import("dflash.zig").Drafter;
    const dr: *const Drafter = @ptrFromInt(@alignOf(Drafter));
    var cand: [8]u8 = @splat(0);
    var gh: [8]u8 = @splat(0);
    try block.downloadResults(dr, &e, &cand, 0x1000, &gh, 0x2000, true);
    try std.testing.expectEqual(@as(usize, 1), Fake.syncs);
    try std.testing.expectEqual(@as(usize, 2), Fake.copies);
    try std.testing.expectEqual(@as(u8, 0x5a), cand[0]);
    try std.testing.expectEqual(@as(u8, 0x5a), gh[0]);
    try block.downloadResults(dr, &e, &cand, 0x1000, &gh, 0x2000, false);
    try std.testing.expectEqual(@as(usize, 3), Fake.syncs);
    try std.testing.expectEqual(@as(usize, 4), Fake.copies);
    try block.download(dr, &e, &cand, 0x1000);
    try std.testing.expectEqual(@as(usize, 4), Fake.syncs);
    try std.testing.expectEqual(@as(usize, 5), Fake.copies);
}
