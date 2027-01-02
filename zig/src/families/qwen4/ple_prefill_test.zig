const std = @import("std");
const t = std.testing;
const ngram = @import("hybrid_ngram");
const prefill = @import("ple_prefill.zig");
const rows = @import("ple_rows.zig");
const staging = @import("cuda_ple_rows.zig");
const bound = @import("ple_bound.zig");
const cfg = @import("config.zig");
const frames = @import("state_test.zig");
const State = @import("state.zig").State(frames.Backend);
const Snapshot = @import("snapshot.zig").Snapshot(frames.Backend);
const width = 5;
const prompt = [_]u32{ 3, 7, 11, 5, 19, 23, 2, 9, 3, 17, 29, 13, 5, 11, 7, 2, 2, 3, 19, 13, 23, 5, 11, 17, 9, 3, 29, 7, 19, 5, 13, 2, 23, 17, 3, 11, 29, 7, 9, 5, 19 };

const MockPleDriver = struct {};
const MockPleStream = struct { d: *MockPleDriver };
const MockPleDeviceBuffer = struct { d: *MockPleDriver, bytes: []u8, len: usize };
const MockPleCopyStage = struct {
    pub const Buffer = struct { bytes: []align(2) u8 };
    pub const minimum_capacity: usize = 4096;
    storage: [8192]u8 align(2) = undefined,
    buf: ?Buffer = null,
    used: usize = 0,

    pub fn take(s: *@This(), _: *MockPleDriver, len: usize) error{CopySourceLimit}![]align(2) u8 {
        if (len > s.storage.len) return error.CopySourceLimit;
        const capacity = @max(len, minimum_capacity);
        if (s.buf == null or s.buf.?.bytes.len < capacity) s.buf = .{ .bytes = s.storage[0..capacity] };
        s.used = len;
        return s.storage[0..len];
    }

    pub fn copyTo(s: *@This(), dst: MockPleDeviceBuffer, offset: usize, _: MockPleStream) error{CopySourceLimit}!void {
        const source = s.buf orelse return error.CopySourceLimit;
        if (dst.len != dst.bytes.len or offset > dst.len or s.used > dst.len - offset or s.used > source.bytes.len) return error.CopySourceLimit;
        @memcpy(dst.bytes[offset..][0..s.used], source.bytes[0..s.used]);
    }

    pub fn deinit(s: *@This()) void {
        s.buf = null;
        s.used = 0;
    }
};
const MockPleCuda = struct {
    pub const Driver = MockPleDriver;
    pub const Stream = MockPleStream;
    pub const DeviceBuffer = MockPleDeviceBuffer;
    pub const copy_source = struct {
        pub const Stage = MockPleCopyStage;
        pub fn admit(_: *MockPleDriver) !void {}
        pub fn current() usize {
            return 0;
        }
        pub fn spareCount() usize {
            return 0;
        }
        pub fn dropSpares(_: *MockPleDriver, _: usize) void {}
    };
};

const Table = struct {
    bytes: []u8,
    shards: [2][]const u8,
    fp8: bool,
    lut: [256]u16,
    reads: usize = 0,

    fn open(a: std.mem.Allocator, policy: ngram.View, fp8: bool) !Table {
        const last = policy.sizes.len - 1;
        const count = (policy.offsets[last] + @as(usize, @intCast(policy.sizes[last])) + 1) / 2;
        const size = width * @as(usize, if (fp8) 1 else 2);
        const bytes = try a.alloc(u8, count * size * 2);
        for (bytes, 0..) |*v, i| v.* = @truncate(i *% 37 +% i / size);
        var lut: [256]u16 = undefined;
        const q = @import("core").quant;
        for (&lut, 0..) |*v, i| v.* = q.convert.bf16(@as(f32, @floatCast(q.fp8.e4m3(@intCast(i)))) * 0.125);
        return .{ .bytes = bytes, .shards = .{ bytes[0 .. count * size], bytes[count * size ..] }, .fp8 = fp8, .lut = lut };
    }
    fn cache(s: *Table) @import("batch_lookup.zig").CachedPle {
        return .{ .shards = &s.shards, .rows_per_shard = s.shards[0].len / (width * @as(usize, if (s.fp8) 1 else 2)), .cols = width, .is_bf16 = !s.fp8, .fp8_lut = s.lut };
    }
    pub fn rowBytes(s: *Table, _: []const u8, id: usize, len: usize, _: anytype) !?[]const u8 {
        const c = s.cache();
        const size = len * @as(usize, if (s.fp8) 1 else 2);
        return s.shards[id / c.rows_per_shard][id % c.rows_per_shard * size ..][0..size];
    }
    pub fn rowRegion(s: *Table, _: []const u8, id: usize, _: usize, _: anytype) !?[]const u8 {
        return s.shards[id / s.cache().rows_per_shard];
    }
    pub fn lookup(s: *Table, name: []const u8, id: usize, out: []u16, _: anytype) !void {
        s.reads += 1;
        const bytes = (try s.rowBytes(name, id, out.len, {})).?;
        for (out, 0..) |*v, i| v.* = if (s.fp8) s.lut[bytes[i]] else std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
    }
    pub fn lookupPleBatch(s: *Table, _: []const u8, ids: []const usize, count: usize, heads: usize, w: usize, out: []u16, _: anytype) !void {
        s.reads += ids.len;
        return @import("batch_lookup.zig").runPleBatch(s.cache(), ids, count, heads, w, out);
    }
};

const Prefix = struct {
    tokens: []const u32,
    pub fn history(s: *const Prefix) []const u32 {
        return s.tokens;
    }
};
const Segment = struct { state: *const Prefix, tokens: []const u32 };

fn prepare(h: *prefill.History, policy: ngram.View, history: []const u32, tokens: []const u32) !void {
    const c = .{ .ngram = policy.ngram, .ple_eos = policy.eos, .vocab = policy.vocab };
    const prefix: Prefix = .{ .tokens = history };
    var gathered: [128]u32 = undefined;
    try h.gather(t.failing_allocator, &c, &[_]Segment{.{ .state = &prefix, .tokens = tokens }}, gathered[0..tokens.len]);
    try t.expectEqualSlices(u32, tokens, gathered[0..tokens.len]);
}

fn compare(h: *prefill.History, policy: ngram.View, history: []const u32, tokens: []const u32) !void {
    var window: rows.Window = .{};
    defer window.deinit(t.allocator);
    const want = try window.select(t.allocator, policy, policy.eos, history, tokens);
    var ids: [128 * 32]usize = undefined;
    const got = ids[0..want.len];
    try h.ids(policy, 0, tokens, got);
    try t.expectEqualSlices(usize, want, got);
}

test "Qwen4 PLE prefill: every chunk size and layer policy preserves IDs and BF16 or FP8 staged bytes" {
    for ([_]usize{ 2, 3, 5, 16 }) |order| for (0..3) |ordinal| {
        var policy = try ngram.Policy.init(t.allocator, order, 2, 32, 2, 17, 7, ordinal);
        defer policy.deinit();
        const p = policy.view();
        for ([_]bool{ false, true }) |fp8| {
            var table = try Table.open(t.allocator, p, fp8);
            defer t.allocator.free(table.bytes);
            for (1..17) |chunk| {
                var h: prefill.History = .{};
                var at: usize = 0;
                while (at < prompt.len) {
                    const tokens = prompt[at..@min(at + chunk, prompt.len)];
                    try prepare(&h, p, prompt[0..at], tokens);
                    try compare(&h, p, prompt[0..at], tokens);
                    const n = tokens.len * p.sizes.len;
                    var ids: [16 * 30]usize = undefined;
                    try h.ids(p, 0, tokens, ids[0..n]);
                    var want: [16 * 30 * width]u16 = undefined;
                    const sink: rows.Staged = .{ .segment = want[0 .. n * width], .dim = p.sizes.len * width, .width = width };
                    try rows.stage(t.allocator, &table, "t", p, p.eos, prompt[0..at], tokens, width, {}, sink, null);
                    for ([_]bool{ false, true }) |hint| {
                        var got: [16 * 30 * width]u16 = undefined;
                        const reads = table.reads;
                        try staging.fill(t.allocator, &table, "t", ids[0..n], tokens.len, p.sizes.len, width, got[0 .. n * width], {}, null, if (hint) .{} else null);
                        try t.expectEqual(reads + n, table.reads);
                        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0 .. n * width]), std.mem.sliceAsBytes(got[0 .. n * width]));
                    }
                    h.clear();
                    at += tokens.len;
                }
            }
        }
    };
}

test "Qwen4 PLE prefill: snapshot resumes at every boundary and partial keep or abort uses committed history" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var policy = try ngram.Policy.init(t.allocator, c.ngram, c.ngram_heads, c.vocab, @intCast(c.ple_eos), c.ngram_vocab, c.seed, 0);
    defer policy.deinit();
    var b: frames.Backend = .{};
    var state = try State.open(t.allocator, &b, &c, 64, 16, std.math.maxInt(u64));
    defer state.close() catch unreachable;
    for (1..33) |cut| {
        try state.reset();
        var at: usize = 0;
        while (at < cut) {
            const n = @min(@as(usize, 16), cut - at);
            try state.begin(n);
            try frames.complete(&state, prompt[at..][0..n]);
            try state.keep(n);
            at += n;
        }
        var snap = try Snapshot.open(t.allocator, &state, @splat(3), std.math.maxInt(u64));
        defer snap.close() catch unreachable;
        try snap.capture(&state, @splat(3));
        for (0..5) |kept| {
            try state.reset();
            try snap.restore(&state, @splat(3));
            var h: prefill.History = .{};
            const next = prompt[cut..][0..4];
            try prepare(&h, policy.view(), state.history(), next);
            try compare(&h, policy.view(), prompt[0..cut], next);
            try state.begin(next.len);
            try frames.complete(&state, next);
            try state.keep(kept);
            h.clear();
            try t.expectEqualSlices(u32, prompt[0 .. cut + kept], state.history());
            const following = prompt[cut + kept ..][0..3];
            try prepare(&h, policy.view(), state.history(), following);
            try compare(&h, policy.view(), prompt[0 .. cut + kept], following);
            try state.begin(following.len);
            try frames.complete(&state, following);
            try state.abort();
            h.clear();
            try prepare(&h, policy.view(), state.history(), following);
            try compare(&h, policy.view(), prompt[0 .. cut + kept], following);
            try t.expectError(error.Qwen4StateMissingBase, state.abort());
            h.clear();
            try t.expectEqual(@as(usize, 0), h.count);
        }
    }
}

fn sameIds(want: []const usize, got: []const usize) !void {
    if (!std.mem.eql(usize, want, got)) return error.PleRowMismatch;
}

test "Qwen4 PLE prefill: planted wrong boundary hash, resume offset and dropped token fail exactness" {
    var policy = try ngram.Policy.init(t.allocator, 5, 2, 32, 2, 701, 7, 2);
    defer policy.deinit();
    const p = policy.view();
    const at = 20;
    const tokens = prompt[at..][0..8];
    var h: prefill.History = .{};
    try prepare(&h, p, prompt[0..at], tokens);
    var want: [64]usize = undefined;
    try h.ids(p, 0, tokens, &want);
    var wrong: [64]usize = undefined;
    const saved = h.shifted[0][1];
    h.shifted[0][1] = 31;
    try h.ids(p, 0, tokens, &wrong);
    try t.expectError(error.PleRowMismatch, sameIds(&want, &wrong));
    h.shifted[0][1] = saved;
    try prepare(&h, p, prompt[0 .. at - 1], tokens);
    try h.ids(p, 0, tokens, &wrong);
    try t.expectError(error.PleRowMismatch, sameIds(&want, &wrong));
    var dropped: [7]u32 = undefined;
    @memcpy(dropped[0..3], tokens[0..3]);
    @memcpy(dropped[3..], tokens[4..]);
    try prepare(&h, p, prompt[0..at], &dropped);
    try h.ids(p, 0, &dropped, wrong[0..56]);
    try t.expectError(error.PleRowMismatch, sameIds(&want, wrong[0..56]));
    try t.expectError(error.PleRowMismatch, sameIds(want[32..40], wrong[24..32]));
}

test "Qwen4 PLE prefill: interleaved streams isolate EOS tails and release clears failed gathers" {
    var policy = try ngram.Policy.init(t.allocator, 5, 2, 32, 2, 17, 7, 0);
    defer policy.deinit();
    const p = policy.view();
    const c = .{ .ngram = p.ngram, .ple_eos = p.eos, .vocab = p.vocab, .ple_count = @as(usize, 1) };
    const Gpu = struct { c: *const @TypeOf(c), ple_history: prefill.History = .{} };
    var gpu: Gpu = .{ .c = &c };
    var verifier: @import("verifier_plan.zig").Plan = .{};
    const first: Prefix = .{ .tokens = prompt[0..17] };
    const second: Prefix = .{ .tokens = &.{ 31, 29, 23, 19 } };
    const items = [_]Segment{ .{ .state = &first, .tokens = prompt[17..23] }, .{ .state = &second, .tokens = &.{ 7, 2, 3 } } };
    const gathered = try prefill.gather(&gpu, &verifier, t.failing_allocator, &items, 9);
    var want: rows.Window = .{};
    defer want.deinit(t.allocator);
    var ids: [48]usize = undefined;
    try gpu.ple_history.ids(p, 0, items[0].tokens, &ids);
    try t.expectEqualSlices(usize, try want.select(t.allocator, p, p.eos, first.tokens, items[0].tokens), &ids);
    try gpu.ple_history.ids(p, 6, items[1].tokens, ids[0..24]);
    try t.expectEqualSlices(usize, try want.select(t.allocator, p, p.eos, second.tokens, items[1].tokens), ids[0..24]);
    prefill.release(&gpu, &verifier, t.failing_allocator, gathered);
    for (gpu.ple_history.shifted[0..9]) |row| try t.expectEqual(@as([16]u32, @splat(0)), row);
    try t.expectError(error.Qwen4PleHistory, gpu.ple_history.ids(p, 0, items[0].tokens, &ids));
    try t.expectError(error.WrongTokenCount, prefill.gather(&gpu, &verifier, t.failing_allocator, &items, 8));
    try t.expectEqual(@as(usize, 0), gpu.ple_history.count);
    const bad = [_]Segment{.{ .state = &first, .tokens = &.{ 5, 32 } }};
    try t.expectError(error.NgramTokenOutOfRange, prefill.gather(&gpu, &verifier, t.failing_allocator, &bad, 2));
    try t.expectEqual(@as(usize, 0), gpu.ple_history.count);
    try t.expectEqualSlices(u32, &.{ 0, 0 }, verifier.ids[0..2]);
    try t.expectError(error.OutOfMemory, prefill.gather(&gpu, &verifier, t.failing_allocator, &items, 129));
}

test "Qwen4 PLE prefill: a full shared round keeps all eight windows independent without history allocations" {
    var policy = try ngram.Policy.init(t.allocator, 3, 2, 32, 2, 701, 7, 1);
    defer policy.deinit();
    const p = policy.view();
    const c = .{ .ngram = p.ngram, .ple_eos = p.eos, .vocab = p.vocab };
    var prefixes: [8]Prefix = undefined;
    var segments: [8]Segment = undefined;
    for (&prefixes, &segments, 0..) |*prefix, *segment, i| {
        prefix.* = .{ .tokens = prompt[0 .. i * 3] };
        segment.* = .{ .state = prefix, .tokens = prompt[i .. i + 16] };
    }
    var h: prefill.History = .{};
    defer h.clear();
    var gathered: [128]u32 = undefined;
    try h.gather(t.failing_allocator, &c, &segments, &gathered);
    var window: rows.Window = .{};
    defer window.deinit(t.allocator);
    var ids: [64]usize = undefined;
    for (segments, 0..) |segment, i| {
        try t.expectEqualSlices(u32, segment.tokens, gathered[i * 16 ..][0..16]);
        try h.ids(p, i * 16, segment.tokens, &ids);
        try t.expectEqualSlices(usize, try window.select(t.failing_allocator, p, p.eos, segment.state.history(), segment.tokens), &ids);
    }
}

test "Qwen4 PLE prefill: capped advice and row reads preserve the exact gathered payload" {
    var policy = try ngram.Policy.init(t.allocator, 3, 2, 32, 2, 17, 7, 0);
    defer policy.deinit();
    const p = policy.view();
    var table = try Table.open(t.allocator, p, false);
    defer t.allocator.free(table.bytes);
    var h: prefill.History = .{};
    try prepare(&h, p, prompt[0..15], prompt[15..31]);
    var ids: [64]usize = undefined;
    try h.ids(p, 0, prompt[15..31], &ids);
    var want: [64 * width]u16 = undefined;
    try staging.fill(t.allocator, &table, "t", &ids, 16, 4, width, &want, {}, null, null);
    const Release = struct {
        fn call(_: ?*anyopaque, _: usize, _: usize) error{Qwen4PleHostRelease}!void {}
    };
    var b = try bound.Bound.init(t.allocator, 2 * bound.granule(), .{ .call = Release.call });
    defer b.deinit();
    var got: [64 * width]u16 = undefined;
    try staging.fill(t.allocator, &table, "t", &ids, 16, 4, width, &got, {}, &b, .{});
    try t.expectEqualSlices(u16, &want, &got);
    try t.expect(b.stats.resident > 0 and b.stats.peak <= b.cap and b.stats.advised <= b.cap);
}

test "Qwen4 CUDA PLE staging: read-ahead cap is shared across chunks without changing rows" {
    const rows_per_shard = 20_000;
    const shard_bytes = rows_per_shard * width * @sizeOf(u16);
    const bytes = try t.allocator.alloc(u8, 2 * shard_bytes);
    defer t.allocator.free(bytes);
    for (bytes, 0..) |*v, i| v.* = @truncate(i *% 37 +% i / 19);
    var table: Table = .{ .bytes = bytes, .shards = .{ bytes[0..shard_bytes], bytes[shard_bytes..] }, .fp8 = false, .lut = undefined };
    const count = 2 * rows_per_shard;
    const ids = try t.allocator.alloc(usize, count);
    defer t.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const want = try t.allocator.alloc(u16, count * width);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(u16, count * width);
    defer t.allocator.free(got);
    try staging.fill(t.allocator, &table, "t", ids, count, 1, width, want, {}, null, null);

    const Release = struct {
        fn call(_: ?*anyopaque, _: usize, _: usize) error{Qwen4PleHostRelease}!void {}
    };
    const cap = 2 * bound.granule();
    var b = try bound.Bound.init(t.allocator, cap, .{ .call = Release.call });
    defer b.deinit();
    var window_clip = b.advise(.{});
    const chunks = 4;
    for (0..chunks) |chunk| {
        const first = chunk * (count / chunks);
        const n = count / chunks;
        try staging.fillChunk(t.allocator, &table, "t", ids[first..][0..n], n, 1, width, got[first * width ..][0 .. n * width], {}, &b, .{}, &window_clip);
    }
    try t.expectEqualSlices(u16, want, got);
    try t.expectEqual(cap, b.stats.advised);
    try t.expect(b.stats.advised <= b.cap);
}

test "Qwen4 CUDA PLE staging: production window shares read-ahead cap across chunks and reports pinned high water" {
    var policy = try ngram.Policy.init(t.allocator, 2, 2, 512, 2, 17, 7, 0);
    defer policy.deinit();
    const view = policy.view();
    var table = try Table.open(t.allocator, view, false);
    defer t.allocator.free(table.bytes);

    const token_count = 4096;
    const heads = 2;
    const stride = (heads * width) * @sizeOf(u16);
    var tokens: [token_count]u32 = undefined;
    var random: u32 = 0x12345678;
    for (&tokens) |*token| {
        random = random *% 1664525 +% 1013904223;
        token.* = random >> 24;
    }
    const ids = try t.allocator.alloc(usize, token_count * heads);
    defer t.allocator.free(ids);
    var history: prefill.History = .{};
    try history.ids(view, 0, &tokens, ids);

    const output_len = token_count * heads * width;
    const want = try t.allocator.alloc(u16, output_len);
    defer t.allocator.free(want);
    try staging.fill(t.allocator, &table, "t", ids, token_count, heads, width, want, {}, null, null);
    const output = try t.allocator.alloc(u8, output_len * @sizeOf(u16));
    defer t.allocator.free(output);

    const C = .{ .ngram = @as(usize, 2), .ngram_heads = @as(usize, 2), .ple_dim = @as(usize, heads * width) };
    var driver: MockPleDriver = .{};
    var backend = struct {
        driver: *MockPleDriver,
        stream: MockPleStream,
        pub fn enter(_: *@This()) !void {}
    }{ .driver = &driver, .stream = .{ .d = &driver } };
    const Release = struct {
        fn call(_: ?*anyopaque, _: usize, _: usize) error{Qwen4PleHostRelease}!void {}
    };
    const cap = 2 * bound.granule();
    var host_bound = try bound.Bound.init(t.allocator, cap, .{ .call = Release.call });
    defer host_bound.deinit();
    const Gpu = struct {
        c: *const @TypeOf(C),
        backend: *@TypeOf(backend),
        ple_history: prefill.History = .{},
        ple_staging: staging.Staging(MockPleCuda) = .{ .limit = 8192 },
        ple_bound: ?*bound.Bound,
        ple_readahead: bool = true,
    };
    var gpu: Gpu = .{ .c = &C, .backend = &backend, .ple_bound = &host_bound };
    const weights = .{ .table = "t", .policy = view };
    const embedding = .{ .buffer = MockPleDeviceBuffer{ .d = &driver, .bytes = output, .len = output.len }, .offset = 0 };
    var problem: cfg.Problem = .{};

    try staging.stage(MockPleCuda, &gpu, t.allocator, &table, weights, &tokens, embedding, 0, &problem);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), output);
    try t.expectEqual(cap, host_bound.stats.advised);
    try t.expect(host_bound.stats.advised <= host_bound.cap);
    const expected_slot_bytes: usize = @max(@as(usize, 8192) / 2 / stride * stride, MockPleCopyStage.minimum_capacity);
    try t.expectEqual(expected_slot_bytes * 2, gpu.ple_staging.highWater());
    try t.expect(gpu.ple_staging.highWater() <= gpu.ple_staging.limit);

    var no_ahead_bound = try bound.Bound.init(t.allocator, cap, .{ .call = Release.call });
    defer no_ahead_bound.deinit();
    var no_ahead_gpu: Gpu = .{ .c = &C, .backend = &backend, .ple_bound = &no_ahead_bound, .ple_readahead = false };
    try staging.stage(MockPleCuda, &no_ahead_gpu, t.allocator, &table, weights, &tokens, embedding, 0, &problem);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), output);
    try t.expectEqual(@as(usize, 0), no_ahead_bound.stats.advised);
    try t.expect(no_ahead_bound.stats.peak <= no_ahead_bound.cap);
    try t.expect(no_ahead_gpu.ple_staging.highWater() <= no_ahead_gpu.ple_staging.limit);
}

test "Qwen4 CUDA PLE decode graph staging: stageRowsTo records actual pinned high water" {
    var policy = try ngram.Policy.init(t.allocator, 2, 2, 32, 2, 17, 7, 0);
    defer policy.deinit();
    const view = policy.view();
    var table = try Table.open(t.allocator, view, false);
    defer t.allocator.free(table.bytes);
    const C = .{ .ngram = @as(usize, 2), .ngram_heads = @as(usize, 2), .ple_dim = @as(usize, 2 * width) };
    var driver: MockPleDriver = .{};
    const stream: MockPleStream = .{ .d = &driver };
    const Gpu = struct {
        c: *const @TypeOf(C),
        ple_staging: staging.Staging(MockPleCuda) = .{ .limit = 8192 },
        ple_bound: ?*bound.Bound = null,
    };
    var gpu: Gpu = .{ .c = &C };
    const count = 100;
    const heads = 2;
    const ids = try t.allocator.alloc(usize, count * heads);
    defer t.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const output_len = count * heads * width;
    const want = try t.allocator.alloc(u16, output_len);
    defer t.allocator.free(want);
    try staging.fill(t.allocator, &table, "t", ids, count, heads, width, want, {}, null, null);
    const first = try t.allocator.alloc(u8, output_len * @sizeOf(u16));
    defer t.allocator.free(first);
    const second = try t.allocator.alloc(u8, output_len * @sizeOf(u16));
    defer t.allocator.free(second);

    try staging.stageRowsTo(MockPleCuda, &gpu, t.allocator, &table, "t", ids, count, heads, width, .{ .d = &driver, .bytes = first, .len = first.len }, stream, {}, null);
    try staging.stageRowsTo(MockPleCuda, &gpu, t.allocator, &table, "t", ids, count, heads, width, .{ .d = &driver, .bytes = second, .len = second.len }, stream, {}, null);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), first);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), second);
    const expected_slot_bytes: usize = @max(count * C.ple_dim * @sizeOf(u16), MockPleCopyStage.minimum_capacity);
    try t.expectEqual(expected_slot_bytes * 2, gpu.ple_staging.highWater());
    try t.expect(gpu.ple_staging.highWater() <= gpu.ple_staging.limit);
}

fn wideGather(a: std.mem.Allocator, invalid: bool, wrong_count: bool) !void {
    const c = .{ .ngram = @as(usize, 3), .ngram_heads = @as(usize, 2), .ple_eos = @as(u32, 2), .vocab = @as(usize, 32), .ple_count = @as(usize, 1) };
    const Gpu = struct { c: *const @TypeOf(c), ple_history: prefill.History = .{} };
    var gpu: Gpu = .{ .c = &c };
    var verifier: @import("verifier_plan.zig").Plan = .{};
    var tokens: [2048]u32 = @splat(7);
    if (invalid) tokens[1000] = 32;
    const prefix: Prefix = .{ .tokens = &.{ 3, 11, 5 } };
    const items = [_]Segment{.{ .state = &prefix, .tokens = &tokens }};
    const result = prefill.gather(&gpu, &verifier, a, &items, tokens.len + @intFromBool(wrong_count));
    if (invalid or wrong_count) {
        try t.expectError(if (invalid) error.NgramTokenOutOfRange else error.WrongTokenCount, result);
        try t.expectEqual(@as(usize, 0), gpu.ple_history.count);
        try t.expect(gpu.ple_history.spill == null);
    } else {
        const got = try result;
        defer prefill.release(&gpu, &verifier, a, got);
        try t.expectEqualSlices(u32, &tokens, got);
        try t.expect(gpu.ple_history.spill != null);
    }
}

test "Qwen4 PLE prefill: wide token and history allocations unwind at every failure" {
    try t.checkAllAllocationFailures(t.allocator, wideGather, .{ false, false });
    try wideGather(t.allocator, true, false);
    try wideGather(t.allocator, false, true);
}
