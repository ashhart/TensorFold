const std = @import("std");
const t = std.testing;
const C = @import("cuda");
const family = @import("qwen4").family;
const prefill = family.ple_prefill;
const Gpu = family.cuda_gpu.Gpu(C);
const Model = family.model.Model(Gpu.Storage);

const Driver = struct {
    const Copy = struct { to: u64, from: []const u8 };
    var a: std.mem.Allocator = undefined;
    var held: [64]?[]align(16) u8 = @splat(null);
    var copies: [64]Copy = undefined;
    var pending: usize = 0;
    var queued: usize = 0;
    var done: usize = 0;
    var events: [64]usize = undefined;
    var event_count: usize = 0;
    var waits: usize = 0;
    var peak: usize = 0;
    var live: usize = 0;
    var largest: usize = 0;
    var allocs: usize = 0;
    var frees: usize = 0;
    var early: usize = 0;
    var fail_copy: bool = false;
    var fail_event: bool = false;
    var fail_wait: bool = false;
    var source: usize = 0;
    var allocator_failed: bool = false;

    fn alloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) C.abi.Result {
        const bytes = a.alignedAlloc(u8, .@"16", len) catch {
            allocator_failed = true;
            return C.abi.error_not_ready;
        };
        for (&held) |*slot| if (slot.* == null) {
            slot.* = bytes;
            out.* = bytes.ptr;
            allocs += 1;
            live += len;
            peak = @max(peak, live);
            largest = @max(largest, len);
            return 0;
        };
        a.free(bytes);
        return C.abi.error_not_ready;
    }
    fn free(ptr: ?*anyopaque) callconv(.c) C.abi.Result {
        for (copies[0..pending]) |item| if (@intFromPtr(item.from.ptr) == @intFromPtr(ptr)) {
            early += 1;
        };
        for (&held) |*slot| if (slot.*) |bytes| {
            if (@intFromPtr(bytes.ptr) == @intFromPtr(ptr)) {
                live -= bytes.len;
                a.free(bytes);
                slot.* = null;
                frees += 1;
                return 0;
            }
        };
        return 1;
    }
    fn copy(to: u64, from: ?*const anyopaque, len: usize, _: C.abi.Stream) callconv(.c) C.abi.Result {
        source = @intFromPtr(from);
        if (fail_copy) return C.abi.error_not_ready;
        copies[pending] = .{ .to = to, .from = @as([*]const u8, @ptrCast(from.?))[0..len] };
        pending += 1;
        queued += 1;
        return 0;
    }
    fn finish(through: usize) C.abi.Result {
        waits += 1;
        if (fail_wait) return C.abi.error_not_ready;
        const n = through -| done;
        for (copies[0..n]) |item| {
            const dst: [*]u8 = @ptrFromInt(item.to);
            @memcpy(dst[0..item.from.len], item.from);
        }
        std.mem.copyForwards(Copy, copies[0 .. pending - n], copies[n..pending]);
        pending -= n;
        done += n;
        return 0;
    }
    fn sync(_: C.abi.Stream) callconv(.c) C.abi.Result {
        return finish(queued);
    }
    fn contextSync() callconv(.c) C.abi.Result {
        return finish(queued);
    }
    fn event(out: *C.abi.Event, _: c_uint) callconv(.c) C.abi.Result {
        events[event_count] = 0;
        event_count += 1;
        out.* = @ptrFromInt(event_count);
        return 0;
    }
    fn record(ev: C.abi.Event, _: C.abi.Stream) callconv(.c) C.abi.Result {
        if (fail_event) return C.abi.error_not_ready;
        events[@intFromPtr(ev) - 1] = queued;
        return 0;
    }
    fn query(ev: C.abi.Event) callconv(.c) C.abi.Result {
        return if (events[@intFromPtr(ev) - 1] > done) C.abi.error_not_ready else 0;
    }
    fn eventSync(ev: C.abi.Event) callconv(.c) C.abi.Result {
        return finish(events[@intFromPtr(ev) - 1]);
    }
    fn destroy(_: C.abi.Event) callconv(.c) C.abi.Result {
        return 0;
    }
    fn current(_: C.abi.Context) callconv(.c) C.abi.Result {
        return 0;
    }
    fn init(allocator: std.mem.Allocator) C.Driver {
        a = allocator;
        pending = 0;
        queued = 0;
        done = 0;
        event_count = 0;
        waits = 0;
        live = 0;
        peak = 0;
        largest = 0;
        allocs = 0;
        frees = 0;
        early = 0;
        source = 0;
        allocator_failed = false;
        fail_copy = false;
        fail_event = false;
        fail_wait = false;
        var d: C.Driver = undefined;
        d.api.cuMemHostAlloc = alloc;
        d.api.cuMemFreeHost = free;
        d.api.cuMemcpyHtoDAsync_v2 = copy;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxSynchronize = contextSync;
        d.api.cuEventCreate = event;
        d.api.cuEventRecord = record;
        d.api.cuEventQuery = query;
        d.api.cuEventSynchronize = eventSync;
        d.api.cuEventDestroy_v2 = destroy;
        d.api.cuCtxSetCurrent = current;
        return d;
    }
    fn settle(d: *const C.Driver) void {
        fail_wait = false;
        C.copy_source.synchronizeStream(d, null) catch unreachable;
        C.copy_source.dropSpares(d, C.copy_source.current());
        std.debug.assert(allocs == frees and early == 0);
    }
};

const Table = struct {
    filled: usize = 0,
    ids: [512]usize = undefined,
    count: usize = 0,
    fail: bool = false,
    calls: usize = 0,
    fail_at: usize = 0,
    mapped: ?[]const u8 = null,
    pitch: usize = 0,
    pub fn lookupPleBatch(s: *Table, _: []const u8, ids: []const usize, _: usize, _: usize, width: usize, out: []u16, _: *family.Problem) !void {
        s.calls += 1;
        s.filled = @intFromPtr(out.ptr);
        for (Driver.copies[0..Driver.pending]) |copy| {
            if (@intFromPtr(copy.from.ptr) == s.filled) return error.UploadBufferStillPending;
        }
        if (s.fail or s.fail_at == s.calls) return error.PlantedLookup;
        @memcpy(s.ids[0..ids.len], ids);
        s.count = ids.len;
        for (ids, 0..) |id, i| {
            const dst = out[i * width ..][0..width];
            if (s.mapped) |data| {
                @memcpy(std.mem.sliceAsBytes(dst), data[id * s.pitch ..][0 .. width * 2]);
            } else {
                for (dst, 0..) |*v, j| v.* = @truncate(id *% 37 +% j *% 4099);
            }
        }
    }
    pub fn rowBytes(_: *Table, _: []const u8, _: usize, _: usize, _: *family.Problem) !?[]const u8 {
        return null;
    }
    pub fn rowRegion(_: *Table, _: []const u8, _: usize, _: usize, _: *family.Problem) !?[]const u8 {
        return null;
    }
    pub fn lookup(_: *Table, _: []const u8, _: usize, _: []u16, _: *family.Problem) !void {
        return error.UnexpectedScalarLookup;
    }
};

const Prefix = struct {
    tail: []const u32 = &.{ 7, 11 },
    pub fn history(s: *const Prefix) []const u32 {
        return s.tail;
    }
};
const Segment = struct { state: *const Prefix, tokens: []const u32 };
const tokens = [_]u32{ 3, 5, 2, 7, 11, 17, 3, 19, 23, 29, 5, 7, 2, 11, 17, 19 };
const multipliers = [_]u64{ 0xfedcba9876543211, 0x123456789abcdef1, 0x7fffffffffffffed };
const sizes = [_]u64{ 701, 709, 719, 727 };
const offsets = [_]usize{ 0, 701, 1410, 2129 };

fn weight(c: *const family.Config) Model.Ple {
    return .{ .key = undefined, .value = undefined, .key_norm = undefined, .query_norm = undefined, .conv_norm = undefined, .conv = undefined, .table = "t", .policy = .{
        .ngram = c.ngram,
        .heads_per_ngram = c.ngram_heads,
        .vocab = c.vocab,
        .eos = @intCast(c.ple_eos),
        .multipliers = &multipliers,
        .sizes = &sizes,
        .offsets = &offsets,
    } };
}

fn prepare(gpu: *Gpu, input: []const u32) !void {
    const prefix: Prefix = .{};
    const items = [_]Segment{.{ .state = &prefix, .tokens = input }};
    const gathered = try prefill.gather(gpu, &gpu.verifier_plan, t.failing_allocator, &items, input.len);
    try t.expectEqualSlices(u32, input, gathered);
}

test "Qwen4 PLE prefill upload: the lookup fills the actual deferred CUDA source with guarded segment offsets" {
    var problem: family.Problem = .{};
    var c = try family.config.parse(t.allocator, @embedFile("../../src/families/qwen4/fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var d = Driver.init(t.allocator);
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(123) };
    var b: Gpu.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
    C.copy_source.setSparesForTest(.{ .count = 4, .bytes = 1 << 20 });
    defer C.copy_source.setSparesForTest(.{ .count = 0, .bytes = 0 });
    defer Driver.settle(&d);
    var gpu: Gpu = .{ .backend = &b, .c = &c, .rounding = .native, .ple_readahead = true };
    defer gpu.ple_staging.deinit();
    var output: [16 * 16 + 32]u16 align(16) = @splat(0xcafe);
    const buffer: C.DeviceBuffer = .{ .d = &d, .ptr = @intFromPtr(&output), .len = @sizeOf(@TypeOf(output)), .borrowed = true };
    const embedding: Gpu.Storage.Buffer = buffer;
    const tensor: family.arena.Arena(Gpu.Storage).Tensor = .{ .buffer = embedding, .offset = 32, .rows = 16, .width = 16, .kind = .bf16 };
    try prepare(&gpu, &tokens);
    defer prefill.release(&gpu, &gpu.verifier_plan, t.allocator, gpu.verifier_plan.ids[0..tokens.len]);
    var table: Table = .{};
    try gpu.stagePle(t.allocator, &table, weight(&c), tokens[0..7], tensor, 0, &problem);
    try t.expectEqual(table.filled, Driver.source);
    const first_source = Driver.source;
    try gpu.stagePle(t.allocator, &table, weight(&c), tokens[7..], tensor, 7, &problem);
    try t.expectEqual(table.filled, Driver.source);
    try t.expect(first_source != Driver.source);
    try t.expectEqual(@as(usize, 2), Driver.pending);
    for (output) |v| try t.expectEqual(@as(u16, 0xcafe), v);
    try b.drain();
    var tail = [_]u32{ 7, 11 };
    var ids: [4]usize = undefined;
    const w = weight(&c);
    for (tokens, 0..) |token, r| {
        try w.policy.step(&tail, token, &ids);
        for (ids, 0..) |id, j| for (0..4) |col| {
            try t.expectEqual(@as(u16, @truncate(id *% 37 +% col *% 4099)), output[16 + r * 16 + j * 4 + col]);
        };
    }
    for (output[0..16]) |v| try t.expectEqual(@as(u16, 0xcafe), v);
    for (output[272..]) |v| try t.expectEqual(@as(u16, 0xcafe), v);
    try t.expectEqual(@as(usize, 0), C.copy_source.retained());
    try t.expectEqual(@as(usize, 0), C.copy_source.spareCount());
    table.fail = true;
    try t.expectError(error.PlantedLookup, gpu.stagePle(t.allocator, &table, w, tokens[0..7], tensor, 0, &problem));
    try t.expectEqual(@as(usize, 2), Driver.allocs);
    try t.expectEqual(@as(usize, 1), Driver.frees);
    try t.expectEqual(@as(usize, 0), C.copy_source.spareCount());
    var short = tensor;
    short.buffer.len = 16;
    try t.expectError(error.Qwen4StateRange, gpu.stagePle(t.allocator, &table, w, tokens[0..7], short, 0, &problem));
    var foreign = tensor;
    var other: C.Driver = undefined;
    foreign.buffer.d = &other;
    try t.expectError(error.Qwen4DeviceContext, gpu.stagePle(t.allocator, &table, w, tokens[0..7], foreign, 0, &problem));
    try t.expectError(error.Qwen4PleHistory, gpu.stagePle(t.allocator, &table, w, tokens[0..1], tensor, 16, &problem));
    try t.expectEqual(@as(usize, 2), Driver.allocs);
}

fn runFailure(a0: std.mem.Allocator, lookup: bool, copy: bool, event: bool) !void {
    var no_resize = t.FailingAllocator.init(a0, .{ .resize_fail_index = 0 });
    const a = no_resize.allocator();
    var problem: family.Problem = .{};
    var c = try family.config.parse(a, @embedFile("../../src/families/qwen4/fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    c.ngram_heads = 16;
    c.ple_dim = 128;
    var d = Driver.init(a);
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(123) };
    var b: Gpu.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
    defer Driver.settle(&d);
    var gpu: Gpu = .{ .backend = &b, .c = &c, .rounding = .native, .ple_readahead = false };
    defer gpu.ple_staging.deinit();
    try prepare(&gpu, &tokens);
    defer prefill.release(&gpu, &gpu.verifier_plan, a, gpu.verifier_plan.ids[0..tokens.len]);
    var w = weight(&c);
    const many_sizes: [32]u64 = @splat(701);
    const many_offsets: [32]usize = @splat(0);
    w.policy.sizes = &many_sizes;
    w.policy.offsets = &many_offsets;
    var output: [16 * 128]u16 align(16) = @splat(0xcafe);
    const buffer: C.DeviceBuffer = .{ .d = &d, .ptr = @intFromPtr(&output), .len = @sizeOf(@TypeOf(output)), .borrowed = true };
    var table: Table = .{ .fail = lookup };
    Driver.fail_copy = copy;
    Driver.fail_event = event;
    Driver.fail_wait = copy or event;
    const result = gpu.stagePle(a, &table, w, &tokens, .{ .buffer = buffer, .offset = 0, .rows = 16, .width = 128, .kind = .bf16 }, 0, &problem);
    if (lookup) {
        try t.expectError(error.PlantedLookup, result);
        try t.expectEqual(@as(usize, 0), Driver.pending);
        try t.expectEqual(Driver.allocs, Driver.frees);
    } else if (copy or event) {
        try t.expectError(error.NotReady, result);
        try t.expectEqual(@as(usize, 1), C.copy_source.retained());
        try t.expectEqual(@as(usize, 0), Driver.frees);
        try t.expectError(error.NotReady, b.drain());
        try t.expectEqual(@as(usize, 1), C.copy_source.retained());
    } else result catch |err| return if (Driver.allocator_failed) error.OutOfMemory else err;
    try t.expectEqual(@as(usize, 0), Driver.early);
}

fn oom(a: std.mem.Allocator) !void {
    try runFailure(a, false, false, false);
}

test "Qwen4 PLE prefill upload: all allocation failures free IDs, pinned storage and gathered history" {
    try t.checkAllAllocationFailures(t.allocator, oom, .{});
}

test "Qwen4 PLE prefill upload: lookup abort frees immediately and failed copies retain custody until drain" {
    try runFailure(t.allocator, true, false, false);
    try runFailure(t.allocator, false, true, false);
    try runFailure(t.allocator, false, false, true);
}

const Wide = struct {
    const dim = 2048;
    const bytes_per_token = dim * 2;
    c: family.Config,
    d: C.Driver,
    context: C.Context,
    backend: Gpu.Storage,
    gpu: Gpu,
    problem: family.Problem = .{},

    fn init(f: *Wide, cap: usize) !void {
        f.problem = .{};
        f.c = try family.config.parse(t.allocator, @embedFile("../../src/families/qwen4/fixtures/tiny-dense.json"), &f.problem);
        f.c.ple_dim = dim;
        f.d = Driver.init(t.allocator);
        f.context = .{ .d = &f.d, .device = 0, .handle = @ptrFromInt(123) };
        f.backend = .{ .driver = &f.d, .stream = C.Stream.borrowed(&f.d, null), .context = &f.context };
        f.gpu = .{ .backend = &f.backend, .c = &f.c, .rounding = .native, .ple_readahead = false };
        f.gpu.ple_staging.limit = cap;
    }

    fn close(f: *Wide) void {
        f.gpu.ple_history.clear();
        f.gpu.ple_staging.deinit();
        Driver.settle(&f.d);
        f.c.deinit();
    }

    fn tensor(f: *Wide, out: []u16) family.arena.Arena(Gpu.Storage).Tensor {
        const buffer: C.DeviceBuffer = .{ .d = &f.d, .ptr = @intFromPtr(out.ptr), .len = out.len * 2, .borrowed = true };
        return .{ .buffer = buffer, .offset = 2, .rows = out.len / dim, .width = dim, .kind = .bf16 };
    }

    fn stage(f: *Wide, table: *Table, w: Model.Ple, input: []const u32, out: []u16, offset: usize) !void {
        try f.gpu.stagePle(t.allocator, table, w, input, f.tensor(out), offset, &f.problem);
    }
};

test "Qwen4 PLE prefill upload: capped ring wraps over page-crossing rows and four resumed sessions" {
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    const rows = [_]u32{ 3, 5, 2, 7, 3, 5, 2, 7, 3, 5, 2, 7, 7, 7, 7, 7 };
    const histories = [_]Prefix{ .{}, .{}, .{ .tail = &.{ 2, 11 } }, .{ .tail = &.{ 7, 7 } } };
    var sessions: [4]Segment = undefined;
    for (&sessions, &histories, 0..) |*s, *h, i| s.* = .{ .state = h, .tokens = rows[i * 4 ..][0..4] };
    const selected_sizes: [4]u64 = .{ 5, 5, 5, 5 };
    const selected_offsets: [4]usize = .{ 0, 5, 10, 15 };
    const width = Wide.dim / 4;
    const pitch = width * 2;
    const page = std.heap.pageSize();
    const raw = try t.allocator.alloc(u8, 2 * page + 20 * pitch);
    defer t.allocator.free(raw);
    const at = std.mem.alignForward(usize, @intFromPtr(raw.ptr), page) - @intFromPtr(raw.ptr);
    const mapped = raw[at + page - 16 ..][0 .. 20 * pitch];
    for (mapped, 0..) |*v, i| v.* = @truncate(i ^ (i >> 5) ^ (i >> 11));
    try t.expect(@intFromPtr(mapped.ptr) % page + pitch > page);
    const words = rows.len * Wide.dim + 2;
    const uncapped = try t.allocator.alloc(u16, words);
    defer t.allocator.free(uncapped);
    const capped = try t.allocator.alloc(u16, words);
    defer t.allocator.free(capped);
    for ([_]usize{ 1 << 20, 2 * Wide.bytes_per_token, Wide.bytes_per_token }, 0..) |cap, run| {
        var f: Wide = undefined;
        try f.init(cap);
        defer f.close();
        const out = if (run == 0) uncapped else capped;
        @memset(out, 0xcafe);
        var w = weight(&f.c);
        w.policy.sizes = &selected_sizes;
        w.policy.offsets = &selected_offsets;
        var gathered: [rows.len]u32 = undefined;
        try f.gpu.ple_history.gather(t.allocator, &f.c, &sessions, &gathered);
        var table: Table = .{ .mapped = mapped, .pitch = pitch };
        if (run == 0) {
            try f.stage(&table, w, &rows, out, 0);
            try t.expectEqual(@as(usize, 1), Driver.queued);
        } else {
            for ([_]usize{ 0, 3, 10 }, [_]usize{ 3, 10, rows.len }) |first, end| {
                try f.stage(&table, w, rows[first..end], out, first);
            }
            const slots: usize = if (run == 1) 2 else 1;
            try t.expectEqual(rows.len, Driver.queued);
            try t.expectEqual(slots, Driver.allocs);
            try t.expectEqual(slots, Driver.pending);
            try t.expectEqual(rows.len - slots, Driver.waits);
            try t.expect(Driver.peak <= cap and Driver.largest <= cap / slots);
        }
        try f.backend.drain();
        try t.expectEqual(@as(u16, 0xcafe), out[0]);
        try t.expectEqual(@as(u16, 0xcafe), out[out.len - 1]);
        if (run != 0) try t.expectEqualSlices(u16, uncapped, out);
        for (sessions, 0..) |s, j| {
            var tail: [2]u32 = s.state.tail[0..2].*;
            var ids: [4]usize = undefined;
            for (s.tokens, 0..) |token, k| {
                try w.policy.step(&tail, token, &ids);
                for (ids, 0..) |id, head| {
                    const at_out = 1 + (j * 4 + k) * Wide.dim + head * width;
                    try t.expectEqualSlices(u8, mapped[id * pitch ..][0..pitch], std.mem.sliceAsBytes(out[at_out..][0..width]));
                }
            }
        }
        try t.expectEqualSlices(u16, out[1..][0 .. 4 * Wide.dim], out[1 + 4 * Wide.dim ..][0 .. 4 * Wide.dim]);
    }
}

test "Qwen4 PLE prefill upload: a cap below one token refuses before lookup, pinned allocation or copy" {
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    var f: Wide = undefined;
    try f.init(Wide.bytes_per_token - 1);
    defer f.close();
    var out: [Wide.dim + 2]u16 = @splat(0xcafe);
    var table: Table = .{};
    try t.expectError(error.Qwen4PleStagingTooSmall, f.stage(&table, weight(&f.c), tokens[0..1], &out, 0));
    try t.expectEqual(@as(usize, 0), table.calls + Driver.allocs + Driver.queued);
    try t.expectError(error.UnsupportedQwen4, family.cuda_ple_rows.stagingLimit(64 << 20, &f.problem));
    try t.expect(std.mem.startsWith(u8, f.problem.name(), "TF_QWEN4_PLE_STAGING_BYTES"));
}

test "Qwen4 PLE prefill upload: failed slot wait stops reuse and teardown keeps both sources until a later drain" {
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    var f: Wide = undefined;
    try f.init(2 * Wide.bytes_per_token);
    defer f.close();
    try prepare(&f.gpu, &tokens);
    var out: [tokens.len * Wide.dim + 2]u16 = @splat(0xcafe);
    var table: Table = .{};
    const w = weight(&f.c);
    try f.stage(&table, w, tokens[0..2], &out, 0);
    Driver.fail_wait = true;
    try t.expectError(error.NotReady, f.stage(&table, w, tokens[2..3], &out, 2));
    try t.expectEqual(@as(usize, 2), table.calls);
    try t.expectEqual(@as(usize, 2), Driver.queued);
    f.gpu.ple_staging.deinit();
    try t.expectEqual(@as(usize, 2), C.copy_source.retained());
    try t.expectError(error.NotReady, f.backend.drain());
    try t.expectEqual(@as(usize, 0), Driver.frees);
    for (out) |word| try t.expectEqual(@as(u16, 0xcafe), word);
    Driver.fail_wait = false;
    try f.backend.drain();
    try t.expectEqual(@as(usize, 0), C.copy_source.retained());
    try t.expectEqual(@as(usize, 2), Driver.frees);
}

test "Qwen4 PLE prefill upload: a cancelled window does not change the next resumed rows" {
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    var f: Wide = undefined;
    try f.init(2 * Wide.bytes_per_token);
    defer f.close();
    try prepare(&f.gpu, &tokens);
    var out: [tokens.len * Wide.dim + 2]u16 = @splat(0xcafe);
    var table: Table = .{ .fail_at = 3 };
    const w = weight(&f.c);
    try t.expectError(error.PlantedLookup, f.stage(&table, w, &tokens, &out, 0));
    prefill.release(&f.gpu, &f.gpu.verifier_plan, t.allocator, f.gpu.verifier_plan.ids[0..tokens.len]);
    try t.expectEqual(@as(usize, 0), f.gpu.ple_history.count);
    try f.backend.drain();
    for (out[1 + 2 * Wide.dim ..]) |word| try t.expectEqual(@as(u16, 0xcafe), word);

    const prefix: Prefix = .{ .tail = tokens[0..2] };
    const resumed = tokens[2..5];
    const segments = [_]Segment{.{ .state = &prefix, .tokens = resumed }};
    var gathered: [resumed.len]u32 = undefined;
    try f.gpu.ple_history.gather(t.allocator, &f.c, &segments, &gathered);
    var next: [resumed.len * Wide.dim + 2]u16 = @splat(0xcafe);
    try f.stage(&table, w, resumed, &next, 0);
    try f.backend.drain();
    var tail = tokens[0..2].*;
    var ids: [4]usize = undefined;
    for (resumed, 0..) |token, r| {
        try w.policy.step(&tail, token, &ids);
        for (ids, 0..) |id, head| for (0..Wide.dim / 4) |col| {
            try t.expectEqual(@as(u16, @truncate(id *% 37 +% col *% 4099)), next[1 + r * Wide.dim + head * (Wide.dim / 4) + col]);
        };
    }
}
