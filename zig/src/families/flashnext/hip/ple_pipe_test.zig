//! Bit-exactness, length-cap fallback, and anchored-batch tests for the double-buffered async PLE pipeline.
const std = @import("std");
const hip = @import("hip");
const cache = @import("cache.zig");
const config = @import("../config.zig");
const anchor = @import("anchor.zig");
const forward = @import("forward.zig");
const model = @import("model.zig");
const ngram = @import("ngram.zig");
const ple_pipe = @import("ple_pipe.zig");
const tables = @import("tables.zig");
const host_pages = @import("../host_pages.zig");

const t = std.testing;

/// Mock HIP runtime backed by host memory so async H2D copies and event/stream ordering execute deterministically.
const MockHip = struct {
    var lock: std.atomic.Mutex = .unlocked;
    var live_allocs: usize = 0;
    var next_handle: usize = 0x1000;
    var copy_bytes_stream: [4]usize = @splat(0);
    var last_h2d_bytes: usize = 0;
    var wait_events: usize = 0;
    var record_events: usize = 0;
    var sync_events: usize = 0;

    fn reset() void {
        live_allocs = 0;
        next_handle = 0x1000;
        copy_bytes_stream = @splat(0);
        last_h2d_bytes = 0;
        wait_events = 0;
        record_events = 0;
        sync_events = 0;
    }

    fn allocBuf(out: *hip.abi.DevicePtr, len: usize) hip.abi.Result {
        while (!lock.tryLock()) std.Thread.yield() catch {};
        defer lock.unlock();
        const p = std.c.malloc(@max(len, 16)) orelse return 2;
        live_allocs += 1;
        out.* = p;
        return 0;
    }

    fn hipMalloc(out: *hip.abi.DevicePtr, len: usize) callconv(.c) hip.abi.Result {
        return allocBuf(out, len);
    }

    fn hipHostMalloc(out: *hip.abi.DevicePtr, len: usize, _: c_uint) callconv(.c) hip.abi.Result {
        return allocBuf(out, len);
    }

    fn freeBuf(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
        if (ptr == null) return 0;
        while (!lock.tryLock()) std.Thread.yield() catch {};
        defer lock.unlock();
        std.c.free(ptr);
        live_allocs -= 1;
        return 0;
    }

    fn h2d(dst: hip.abi.DevicePtr, src: [*]const u8, len: usize) callconv(.c) hip.abi.Result {
        if (len > 0) @memcpy(@as([*]u8, @ptrCast(dst))[0..len], src[0..len]);
        return 0;
    }

    fn h2dAsync(dst: hip.abi.DevicePtr, src: [*]const u8, len: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        if (len > 0) @memcpy(@as([*]u8, @ptrCast(dst))[0..len], src[0..len]);
        last_h2d_bytes = len;
        return 0;
    }

    fn streamCreate(out: *hip.abi.Stream, _: c_uint) callconv(.c) hip.abi.Result {
        next_handle += 16;
        out.* = @ptrFromInt(next_handle);
        return 0;
    }

    fn streamDestroy(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        return 0;
    }

    fn streamSync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        return 0;
    }

    fn streamWait(_: hip.abi.Stream, _: hip.abi.Event, _: c_uint) callconv(.c) hip.abi.Result {
        wait_events += 1;
        return 0;
    }

    fn eventCreate(out: *hip.abi.Event, _: c_uint) callconv(.c) hip.abi.Result {
        next_handle += 16;
        out.* = @ptrFromInt(next_handle);
        return 0;
    }

    fn eventDestroy(_: hip.abi.Event) callconv(.c) hip.abi.Result {
        return 0;
    }

    fn eventRecord(_: hip.abi.Event, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        record_events += 1;
        return 0;
    }

    fn eventSync(_: hip.abi.Event) callconv(.c) hip.abi.Result {
        sync_events += 1;
        return 0;
    }

    fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipMalloc = hipMalloc;
        r.api.hipFree = freeBuf;
        r.api.hipHostMalloc = hipHostMalloc;
        r.api.hipHostFree = freeBuf;
        r.api.hipMemcpyHtoD = h2d;
        r.api.hipMemcpyHtoDAsync = h2dAsync;
        r.api.hipStreamCreateWithFlags = streamCreate;
        r.api.hipStreamDestroy = streamDestroy;
        r.api.hipStreamSynchronize = streamSync;
        r.api.hipStreamWaitEvent = streamWait;
        r.api.hipEventCreateWithFlags = eventCreate;
        r.api.hipEventDestroy = eventDestroy;
        r.api.hipEventRecord = eventRecord;
        r.api.hipEventSynchronize = eventSync;
        return r;
    }
};

/// Synthetic multi-shard n-gram tables (quantized MLX or raw BF16) with deterministic non-zero payload bytes.
const SynthTables = struct {
    shards: []tables.Shard,
    starts: []usize,
    arrays: [3][]u8,
    tabs: tables.Tables,

    fn init(a: std.mem.Allocator, raw: bool) !SynthTables {
        const sizes = [_]usize{ 41, 41, 40, 40 };
        const dims: usize = 64;
        const bits: u8 = if (raw) 16 else 4;
        const group: usize = 32;
        const wb: usize = dims * bits / 8;
        const tb: usize = if (raw) 0 else dims / group * 2;
        const shards = try a.alloc(tables.Shard, sizes.len);
        errdefer a.free(shards);
        const starts = try a.alloc(usize, sizes.len + 1);
        errdefer a.free(starts);
        starts[0] = 0;
        for (sizes, 0..) |n, i| starts[i + 1] = starts[i] + n;
        const total = starts[sizes.len];
        var arrays: [3][]u8 = .{ &.{}, &.{}, &.{} };
        errdefer for (arrays) |arr| if (arr.len > 0) a.free(arr);
        for (&arrays, [_]usize{ wb, tb, tb }, [_]u8{ 13, 29, 47 }) |*arr, width, step| {
            if (width == 0) continue;
            arr.* = try a.alloc(u8, total * width);
            for (arr.*, 0..) |*b, idx| b.* = @truncate((idx *% step +% width +% 3) ^ (idx >> 5));
        }
        for (sizes, 0..) |n, i| {
            const from = starts[i];
            shards[i] = .{
                .words = arrays[0][from * wb ..][0 .. n * wb],
                .scales = if (tb == 0) arrays[0][0..0] else arrays[1][from * tb ..][0 .. n * tb],
                .biases = if (tb == 0) arrays[0][0..0] else arrays[2][from * tb ..][0 .. n * tb],
            };
        }
        const split = tables.Rows.split(starts);
        const rows: tables.Rows = .{
            .shards = shards,
            .starts = starts,
            .wide = split.wide,
            .narrow = split.narrow,
            .extra = split.extra,
            .dims = dims,
            .bits = bits,
            .group = group,
            .table_dtype = .bf16,
            .raw = raw,
        };
        const live = try rows.spans(a);
        errdefer a.free(live);
        var ref: config.PleRef = .{ .eos = 31, .multipliers = .{ 3, 5, 7 }, .sizes = @splat(10), .offsets = @splat(0) };
        for (&ref.offsets, 0..) |*x, i| x.* = @intCast(i * 10);
        return .{
            .shards = shards,
            .starts = starts,
            .arrays = arrays,
            .tabs = .{
                .rows = rows,
                .fp8 = null,
                .hasher = .{ .ref = ref, .per = 8 },
                .workers = .{ .pool = null, .warmer = try host_pages.Warmer.init(a, live) },
                .live = live,
            },
        };
    }

    fn deinit(s: *SynthTables, a: std.mem.Allocator) void {
        s.tabs.deinit(a);
        for (s.arrays) |arr| if (arr.len > 0) a.free(arr);
        a.free(s.starts);
        a.free(s.shards);
    }
};

fn testModel(ple_layer: usize) model.Model {
    var m: model.Model = undefined;
    m.dims.streams = 4;
    m.dims.hidden = 16;
    m.dims.vocab = 64;
    m.dims.index_ratio = 4;
    m.dims.ple_dim = 64 * ngram.heads;
    m.dims.ple_taps = 4;
    m.dims.ngram = 4;
    m.act = .bf16;
    m.ple.layer = ple_layer;
    m.layers = &.{};
    m.taps = .{};
    m.anchor = null;
    m.gdn = null;
    m.mtp = null;
    return m;
}

fn checkParityLayout(raw: bool) !void {
    MockHip.reset();
    const r = MockHip.runtime();
    var synth = try SynthTables.init(t.allocator, raw);
    defer synth.deinit(t.allocator);
    const m = testModel(2);
    const max_rows: usize = 8;

    const pipe = try ple_pipe.Pipe.init(t.allocator, t.io, &r, &synth.tabs, max_rows);
    defer pipe.deinit();

    const stg_bytes = try forward.stagedBytes(&m, &synth.tabs, max_rows) * 2;
    var ref_stg = try hip.HostBuffer.alloc(&r, stg_bytes);
    defer ref_stg.free();
    var async_stg = try hip.HostBuffer.alloc(&r, stg_bytes);
    defer async_stg.free();
    var ref_arena = try hip.Arena.init(&r, stg_bytes * 2);
    defer ref_arena.deinit();
    var async_arena = try hip.Arena.init(&r, stg_bytes * 2);
    defer async_arena.deinit();

    const compute_stream: hip.Stream = .{ .r = &r, .handle = @ptrFromInt(0x8880) };
    const chunks = [_][]const u32{
        &.{ 1, 5, 11, 23, 7 },
        &.{ 2, 4, 6, 8, 10, 12, 14, 16 },
        &.{ 19, 3, 29 },
    };
    var history: [ngram.context]i64 = .{ 31, 31 };
    var pos: usize = 0;

    for (chunks, 0..) |toks, ci| {
        ref_arena.reset();
        async_arena.reset();
        var c: cache.Caches = undefined;
        c.id = 0;
        c.history = history;
        const segs = [_]forward.Seg{.{ .c = &c, .tokens = toks, .pos = pos }};

        var ref_host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = ref_stg, .tables = &synth.tabs };
        const ref_staged = try forward.stageWith(&m, &ref_host, &segs, false, true);
        defer if (ref_staged.later) |ids| t.allocator.free(ids);
        try t.expect(!ref_staged.async_ple);
        try t.expect(ref_staged.later != null);
        const ref_ops: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = compute_stream.handle, .arena = &ref_arena };
        const ref_in = try forward.send(ref_ops, &ref_host, ref_staged);
        try forward.gatherLater(ref_ops, &ref_host, ref_staged, ref_in, ref_staged.later.?);

        var async_host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = async_stg, .tables = &synth.tabs, .ple_pipe = pipe };
        const async_staged = try forward.stageWith(&m, &async_host, &segs, false, true);
        try t.expect(async_staged.async_ple);
        try t.expect(async_staged.later == null);
        const async_ops: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = compute_stream.handle, .arena = &async_arena };
        _ = try forward.send(async_ops, &async_host, async_staged);
        try t.expectEqual(async_staged.words, MockHip.last_h2d_bytes);

        if (ci != 1) try pipe.prefetch(c.id, pos, history, toks);
        const view = try pipe.acquire(c.id, pos, history, toks, compute_stream);
        try pipe.markConsumed(view.slot, compute_stream);

        const n16 = toks.len * ngram.heads;
        const local_len = n16 * 4;
        const words_len = n16 * synth.tabs.wordBytes();
        const tbl_len = n16 * synth.tabs.tableBytes();
        const ref_local: [*]const u8 = @ptrFromInt(ref_in.local);
        const got_local: [*]const u8 = @ptrFromInt(view.local);
        try t.expectEqualSlices(u8, ref_local[0..local_len], got_local[0..local_len]);
        const ref_words: [*]const u8 = @ptrFromInt(ref_in.words);
        const got_words: [*]const u8 = @ptrFromInt(view.words);
        try t.expectEqualSlices(u8, ref_words[0..words_len], got_words[0..words_len]);
        if (tbl_len > 0) {
            const ref_scales: [*]const u8 = @ptrFromInt(ref_in.scales);
            const got_scales: [*]const u8 = @ptrFromInt(view.scales);
            try t.expectEqualSlices(u8, ref_scales[0..tbl_len], got_scales[0..tbl_len]);
            const ref_biases: [*]const u8 = @ptrFromInt(ref_in.biases);
            const got_biases: [*]const u8 = @ptrFromInt(view.biases);
            try t.expectEqualSlices(u8, ref_biases[0..tbl_len], got_biases[0..tbl_len]);
        }

        // Planted negative control on chunk 0: mutating one token must change the gathered words.
        if (ci == 0) {
            var alt_toks = [_]u32{ 2, 5, 11, 23, 7 };
            const alt_view = try pipe.acquire(c.id, pos, history, &alt_toks, compute_stream);
            try pipe.markConsumed(alt_view.slot, compute_stream);
            const alt_words: [*]const u8 = @ptrFromInt(alt_view.words);
            try t.expect(!std.mem.eql(u8, ref_words[0..words_len], alt_words[0..words_len]));
            pipe.invalidate();
        }
        history = ngram.after(history, toks);
        pos += toks.len;
    }

    // Slot reuse across chunks must synchronize copied events and queue wait/record ordering.
    try t.expect(MockHip.record_events >= 6);
    try t.expect(MockHip.wait_events >= 4);
    try t.expect(MockHip.sync_events >= 1);
}

test "Flash Next async PLE: ple_pipe matches gatherLater bit-for-bit across chunks and table layouts" {
    try checkParityLayout(false);
    try t.expectEqual(@as(usize, 0), MockHip.live_allocs);
    try checkParityLayout(true);
    try t.expectEqual(@as(usize, 0), MockHip.live_allocs);
}

test "Flash Next async PLE: tokens.len > max_rows falls back cleanly to gatherLater without error.Invalid" {
    MockHip.reset();
    const r = MockHip.runtime();
    var synth = try SynthTables.init(t.allocator, false);
    defer synth.deinit(t.allocator);
    const m = testModel(2);
    const pipe = try ple_pipe.Pipe.init(t.allocator, t.io, &r, &synth.tabs, 4);
    defer pipe.deinit();

    const stg_bytes = try forward.stagedBytes(&m, &synth.tabs, 8) * 2;
    var stg = try hip.HostBuffer.alloc(&r, stg_bytes);
    defer stg.free();
    var sync_stg = try hip.HostBuffer.alloc(&r, stg_bytes);
    defer sync_stg.free();
    var arena = try hip.Arena.init(&r, stg_bytes * 2);
    defer arena.deinit();
    var sync_arena = try hip.Arena.init(&r, stg_bytes * 2);
    defer sync_arena.deinit();

    const compute_stream: hip.Stream = .{ .r = &r, .handle = @ptrFromInt(0x9990) };
    var c: cache.Caches = undefined;
    c.id = 0;
    c.history = .{ 31, 31 };

    var host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = stg, .tables = &synth.tabs, .ple_pipe = pipe };
    try t.expect(!host.asyncPleEligible(&m, &.{.{ .c = &c, .tokens = &.{}, .pos = 0 }}, false));
    try t.expect(host.asyncPleEligible(&m, &.{.{ .c = &c, .tokens = &.{ 1, 2, 3, 4 }, .pos = 0 }}, false));

    const long_toks = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const segs = [_]forward.Seg{.{ .c = &c, .tokens = &long_toks, .pos = 0 }};
    try t.expect(!host.asyncPleEligible(&m, &segs, false));
    try t.expectError(error.Invalid, pipe.acquire(c.id, 0, c.history, &long_toks, compute_stream));
    try pipe.prefetch(c.id, 0, c.history, &long_toks);

    const staged = try forward.stageWith(&m, &host, &segs, false, true);
    defer if (staged.later) |ids| t.allocator.free(ids);
    try t.expect(!staged.async_ple);
    try t.expect(staged.later != null);
    const ops: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = compute_stream.handle, .arena = &arena };
    const got_in = try forward.send(ops, &host, staged);
    try forward.gatherLater(ops, &host, staged, got_in, staged.later.?);

    var sync_host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = sync_stg, .tables = &synth.tabs };
    const sync_staged = try forward.stage(&m, &sync_host, &segs, false);
    const sync_ops: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = compute_stream.handle, .arena = &sync_arena };
    const want_in = try forward.send(sync_ops, &sync_host, sync_staged);

    const n16 = long_toks.len * ngram.heads;
    const wb = n16 * synth.tabs.wordBytes();
    const tb = n16 * synth.tabs.tableBytes();
    try t.expectEqualSlices(u8, @as([*]const u8, @ptrFromInt(want_in.words))[0..wb], @as([*]const u8, @ptrFromInt(got_in.words))[0..wb]);
    try t.expectEqualSlices(u8, @as([*]const u8, @ptrFromInt(want_in.scales))[0..tb], @as([*]const u8, @ptrFromInt(got_in.scales))[0..tb]);
    try t.expectEqualSlices(u8, @as([*]const u8, @ptrFromInt(want_in.biases))[0..tb], @as([*]const u8, @ptrFromInt(got_in.biases))[0..tb]);
}

test "Flash Next async PLE: pleBatchAnchored multi-stream window stays inline when ple_pipe is set" {
    MockHip.reset();
    const r = MockHip.runtime();
    var synth = try SynthTables.init(t.allocator, false);
    defer synth.deinit(t.allocator);
    var m = testModel(2);
    var sb = [_]anchor.StreamBuf{ .{}, .{} };
    sb[0].pending_kept = 1;
    var anchor_state: anchor.State = undefined;
    anchor_state.slots = &sb;
    anchor_state.active = true;
    m.anchor = &anchor_state;

    const pipe = try ple_pipe.Pipe.init(t.allocator, t.io, &r, &synth.tabs, 8);
    defer pipe.deinit();

    const stg_bytes = try forward.stagedBytes(&m, &synth.tabs, 8) * 2;
    var stg = try hip.HostBuffer.alloc(&r, stg_bytes);
    defer stg.free();

    var c0: cache.Caches = undefined;
    c0.id = 0;
    c0.history = .{ 31, 31 };
    c0.host_kv = null;
    c0.paged = null;
    c0.layout = std.mem.zeroInit(cache.Layout, .{ .cap = 64, .tail_rows = 4 });
    c0.mem = .{ .r = &r, .ptr = @ptrFromInt(0x4000), .len = 4096 };
    c0.cin = .{ .r = &r, .ptr = @ptrFromInt(0x8000), .len = 4096 };
    var c1 = c0;
    c1.id = 1;
    c1.history = .{ 12, 19 };
    c1.mem = .{ .r = &r, .ptr = @ptrFromInt(0xc000), .len = 4096 };
    c1.cin = .{ .r = &r, .ptr = @ptrFromInt(0x10000), .len = 4096 };

    const segs = [_]forward.Seg{
        .{ .c = &c0, .tokens = &.{ 3, 7 }, .pos = 10 },
        .{ .c = &c1, .tokens = &.{ 9, 11 }, .pos = 20 },
    };
    var host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = stg, .tables = &synth.tabs, .ple_pipe = pipe };
    try t.expect(!host.asyncPleEligible(&m, &segs, true));
    const staged = try forward.stageWith(&m, &host, &segs, true, true);
    try t.expect(!staged.async_ple);
    try t.expect(staged.later == null);
    try t.expect(staged.ple_anchor_batch);
    try t.expectEqual(@as(usize, 2), staged.ple_tail_count);

    var ref_stg = try hip.HostBuffer.alloc(&r, stg_bytes);
    defer ref_stg.free();
    var ref_host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = ref_stg, .tables = &synth.tabs };
    const ref_staged = try forward.stageWith(&m, &ref_host, &segs, true, false);
    const n16 = 4 * ngram.heads;
    const wb = n16 * synth.tabs.wordBytes();
    const tb = n16 * synth.tabs.tableBytes();
    try t.expectEqualSlices(u8, ref_stg.bytes[ref_staged.words..][0..wb], stg.bytes[staged.words..][0..wb]);
    try t.expectEqualSlices(u8, ref_stg.bytes[ref_staged.scales..][0..tb], stg.bytes[staged.scales..][0..tb]);
    try t.expectEqualSlices(u8, ref_stg.bytes[ref_staged.biases..][0..tb], stg.bytes[staged.biases..][0..tb]);
}

test "Flash Next async PLE device: ple_pipe matches gatherLater bit-for-bit on HIP" {
    if (hip.kernels.arch.len == 0) return error.SkipZigTest;
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var stream = try hip.Stream.init(&r);
    defer stream.deinit();

    for ([_]bool{ false, true }) |raw| {
        var synth = try SynthTables.init(t.allocator, raw);
        defer synth.deinit(t.allocator);
        const m = testModel(2);
        const max_rows: usize = 8;
        const pipe = try ple_pipe.Pipe.init(t.allocator, t.io, &r, &synth.tabs, max_rows);
        defer pipe.deinit();

        const stg_bytes = try forward.stagedBytes(&m, &synth.tabs, max_rows) * 2;
        var ref_stg = try hip.HostBuffer.alloc(&r, stg_bytes);
        defer ref_stg.free();
        var async_stg = try hip.HostBuffer.alloc(&r, stg_bytes);
        defer async_stg.free();
        var ref_arena = try hip.Arena.init(&r, stg_bytes * 2);
        defer ref_arena.deinit();
        var async_arena = try hip.Arena.init(&r, stg_bytes * 2);
        defer async_arena.deinit();

        const chunks = [_][]const u32{
            &.{ 1, 5, 11, 23, 7 },
            &.{ 2, 4, 6, 8, 10, 12, 14, 16 },
            &.{ 19, 3, 29 },
        };
        var history: [ngram.context]i64 = .{ 31, 31 };
        var pos: usize = 0;
        for (chunks) |toks| {
            ref_arena.reset();
            async_arena.reset();
            var c: cache.Caches = undefined;
            c.id = 0;
            c.history = history;
            const segs = [_]forward.Seg{.{ .c = &c, .tokens = toks, .pos = pos }};

            var ref_host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = ref_stg, .tables = &synth.tabs };
            const ref_staged = try forward.stageWith(&m, &ref_host, &segs, false, true);
            defer if (ref_staged.later) |ids| t.allocator.free(ids);
            const ref_ops: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = stream.handle, .arena = &ref_arena };
            const ref_in = try forward.send(ref_ops, &ref_host, ref_staged);
            try forward.gatherLater(ref_ops, &ref_host, ref_staged, ref_in, ref_staged.later.?);

            var async_host: forward.Host = .{ .gpa = t.allocator, .d = &r, .staging = async_stg, .tables = &synth.tabs, .ple_pipe = pipe };
            const async_staged = try forward.stageWith(&m, &async_host, &segs, false, true);
            try t.expect(async_staged.async_ple);
            const async_ops: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = stream.handle, .arena = &async_arena };
            _ = try forward.send(async_ops, &async_host, async_staged);
            try pipe.prefetch(c.id, pos, history, toks);
            const view = try pipe.acquire(c.id, pos, history, toks, stream);
            try pipe.markConsumed(view.slot, stream);
            try stream.synchronize();

            const n16 = toks.len * ngram.heads;
            const lens = [_]usize{ n16 * 4, n16 * synth.tabs.wordBytes(), n16 * synth.tabs.tableBytes(), n16 * synth.tabs.tableBytes() };
            const ref_ptrs = [_]u64{ ref_in.local, ref_in.words, ref_in.scales, ref_in.biases };
            const got_ptrs = [_]u64{ view.local, view.words, view.scales, view.biases };
            for (lens, ref_ptrs, got_ptrs) |len, rp, gp| {
                if (len == 0) continue;
                const rb = try t.allocator.alloc(u8, len);
                defer t.allocator.free(rb);
                const gb = try t.allocator.alloc(u8, len);
                defer t.allocator.free(gb);
                try hip.raw.downloadAddr(&r, rp, rb, stream.handle);
                try hip.raw.downloadAddr(&r, gp, gb, stream.handle);
                try stream.synchronize();
                try t.expectEqualSlices(u8, rb, gb);
            }
            history = ngram.after(history, toks);
            pos += toks.len;
        }
    }
}
